"""The two functional roles: the investigator (tasks a voice hands it) and the secretary
calling a vote because enough voices asked for one. Real PostgreSQL/Redis, scripted model."""

import json

from polyphony import investigator
from polyphony.frame import Frame
from polyphony.secretary import Secretary
from polyphony.voice import Voice, VoiceSpec

from .test_mind import add_voices


def _j(**kw):
    return json.dumps(kw)


async def test_a_voice_hands_a_task_to_the_investigator(stream, settings, fake):
    await add_voices(stream, "ride", "rest")
    await stream.append("convener", "convener", "is the trail open tomorrow?")

    async def script(system, user, json):
        if "Right now you are only listening" in system:
            return _j(speak=False, mood="unsure", reason="need facts", pause_seconds=0,
                      want_vote=False, ask="Check whether the Grand River trail is open tomorrow.")
        if "You are the investigator" in system:
            assert "Asked by ride: Check whether the Grand River trail" in user
            return "The trail is open; the city lists no closures this week."
        raise AssertionError(system[:80])

    fake.script = script
    spec = VoiceSpec(name="ride", text="**Wants** — ride.")
    await Voice(spec, stream, settings, Frame(text="test")).listen()
    tasks = await investigator.open_tasks(stream)
    assert [t["requested_by"] for t in tasks] == ["ride"]
    # The same task from another voice, or a second task from ride, is not queued.
    assert await investigator.request(stream, "rest", "check whether the Grand River trail is "
                                      "open tomorrow", 1) is None
    assert await investigator.request(stream, "ride", "something else", 1) is None

    claimed = await investigator._claim(stream)
    seq = await investigator.run_task(stream, settings, claimed)
    report = (await stream.thoughts())[-1]
    assert report["seq"] == seq and report["kind"] == "report" and report["author"] == "investigator"
    assert report["meta"]["requested_by"] == "ride" and "open" in report["content"]
    assert await investigator.open_tasks(stream) == []

    # A crash after the report was appended but before the task was marked done: the
    # restarted investigator finds the report and does not write a second one.
    from polyphony.db import Investigation
    async with stream.sessions() as s:
        row = await s.get(Investigation, claimed["id"])
        row.status = "running"
        await s.commit()
    assert await investigator.requeue_running(stream) == 1
    again = await investigator._claim(stream)
    assert await investigator.run_task(stream, settings, again) == seq
    assert len([t for t in await stream.thoughts() if t["kind"] == "report"]) == 1


async def test_secretary_looks_when_two_thirds_want_a_vote(stream, settings, fake):
    await add_voices(stream, "ride", "rest", "make")
    seen = []

    async def script(system, user, json):
        assert "You are the secretary" in system
        seen.append((system, user))
        return _j(call_vote=False, question="", options=[])

    fake.script = script
    sec = Secretary(stream, settings)
    await stream.append("convener", "convener", "ride or study?")
    assert not await sec.tick()  # first look marks where it starts
    t = await stream.append("ride", "voice", "ride, it is sunny")
    want = {"speak": False, "mood": "-", "reason": "-", "pause_seconds": 0, "ask": ""}
    await stream.record_listen("ride", t["seq"], {**want, "want_vote": True})
    assert not await sec.tick()  # one of three is not enough
    await stream.record_listen("rest", t["seq"], {**want, "want_vote": True})
    assert await sec.tick()  # two of three: the secretary looks now
    system, user = seen[-1]
    assert "Enough voices think a vote is due now" in system
    assert "2 of 3" in user
    assert not await sec.tick()  # the same wishes do not fire again
