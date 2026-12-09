"""Ordering under concurrent appends, and cadence crash recovery.

The crash here is simulated in-process (a BaseException that nothing catches,
like the process dying mid-call). The real `kill -9` version is
`python scripts/bench.py crash`.
"""

from __future__ import annotations

import json

import pytest

from polyphony import cadence as cad
from polyphony import cadence_graph
from polyphony.benchmarks import ordering
from polyphony.db import Cadence, Thought, VoiceRow

from .conftest import DB_URL, REDIS_URL, voice_name

VOICES = [f"v{i}" for i in range(11)]


class Crash(BaseException):
    """Stands in for the process dying: not an Exception, so nothing swallows it."""


async def add_voices(stream, names):
    async with stream.sessions() as s:
        for n in names:
            s.add(VoiceRow(name=n, text=f"**Wants** — {n}."))
        await s.commit()


def scripted(fake, crash_after=None, crash_round=None):
    """Answer standing and vote; optionally die after `crash_after` answers in a round."""
    answered = {"standing": 0, "vote": 0}

    async def script(system, user, json_):
        rnd = "standing" if "First round: standing" in system else "vote"
        if crash_round == rnd and answered[rnd] >= crash_after:
            raise Crash()
        answered[rnd] += 1
        if rnd == "standing":
            return json.dumps({"weights": {n: {"weight": 0.5, "why": "-"} for n in VOICES}})
        return json.dumps({"support": [1], "reason": f"{voice_name(user)}"})

    async def adapter(system, user, json):  # FakeProvider passes `json=`
        return await script(system, user, json)

    fake.script = adapter
    return answered


async def records(stream, cid):
    ts = [t for t in await stream.thoughts(limit=1000) if t["kind"] == "cadence"]
    return [t for t in ts if (t["meta"] or {}).get("cadence_id") == cid]


async def status(stream, cid):
    async with stream.sessions() as s:
        row = await s.get(Cadence, cid)
        return row.status, row.votes or {}


@pytest.fixture(autouse=True)
def fresh_checkpointer():
    from langgraph.checkpoint.memory import InMemorySaver
    cadence_graph._checkpointer = InMemorySaver()
    yield


async def test_ordered_appends_are_never_seen_out_of_order():
    res = await ordering.run(DB_URL, REDIS_URL, ordered=True, writers=8, per_writer=15,
                             readers=6)
    assert res.late_arrivals == 0 and res.seq_gaps == 0


@pytest.mark.parametrize("rnd", ["standing", "vote"])
async def test_crash_mid_round_resumes_only_unanswered_voices(stream, settings, fake, rnd):
    await add_voices(stream, VOICES)
    scripted(fake, crash_after=4, crash_round=rnd)
    cid = await cad.create_cadence(stream, "Which?", ["a", "b"], "test", "running")
    with pytest.raises(Crash):
        await cadence_graph.start(stream, settings, cid, "Which?", ["a", "b"], "test")
    before = len(fake.calls)

    scripted(fake)  # healthy again
    await cadence_graph.resume_unfinished(stream, settings)
    resumed_calls = len(fake.calls) - before
    st, votes = await status(stream, cid)
    assert st == "resolved" and len(votes) == len(VOICES)
    assert len(await records(stream, cid)) == 1
    # the crashing call itself counts in `before`; 4 answers were kept
    expected = (len(VOICES) - 4) + (len(VOICES) if rnd == "standing" else 0)
    assert resumed_calls == expected


async def test_crash_after_result_appended_does_not_record_twice(stream, settings, fake,
                                                                  monkeypatch):
    await add_voices(stream, VOICES)
    scripted(fake)
    cid = await cad.create_cadence(stream, "Which?", ["a", "b"], "test", "running")
    real_append = stream.append

    async def append_then_die(author, kind, content, mood=None, meta=None):
        t = await real_append(author, kind, content, mood=mood, meta=meta)
        if kind == "cadence":
            raise Crash()
        return t

    monkeypatch.setattr(stream, "append", append_then_die)
    with pytest.raises(Crash):
        await cadence_graph.start(stream, settings, cid, "Which?", ["a", "b"], "test")
    monkeypatch.setattr(stream, "append", real_append)
    assert (await status(stream, cid))[0] == "running"  # resolved is written last

    await cadence_graph.resume_unfinished(stream, settings)
    assert (await status(stream, cid))[0] == "resolved"
    assert len(await records(stream, cid)) == 1


async def test_crash_before_first_checkpoint_runs_from_start(stream, settings, fake):
    await add_voices(stream, VOICES)
    scripted(fake)
    cid = await cad.create_cadence(stream, "Which?", ["a", "b"], "test", "running")
    # nothing ran: as if the process died right after creating the cadence row
    await cadence_graph.resume_unfinished(stream, settings)
    st, votes = await status(stream, cid)
    assert st == "resolved" and len(votes) == len(VOICES)
    assert len(await records(stream, cid)) == 1
