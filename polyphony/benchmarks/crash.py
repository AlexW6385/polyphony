"""Crash recovery of a cadence (the weighted vote), with a real `kill -9`.

Each trial starts a cadence in a child process with the PostgreSQL
checkpointer and a scripted model whose answers take 20-80 ms, kills the child
at a random moment with SIGKILL, then resumes the cadence in this process the
way a restarted server does (`resume_unfinished`). A trial passes when the
cadence ends resolved, with every voice's vote, and exactly one result thought
in the stream. We also count model calls: a cadence needs one per voice per
round (2 x voices); anything above that is work redone because of the crash.

With `--parallel K`, each trial runs K cadences at once while a scripted discussion
keeps appending to the stream, kills the process mid-way, and passes only if all K
resume to a correct result; it also checks that every cadence kept the snapshot it was
called at and that the discussion went on during the votes.

No real model calls; needs PostgreSQL and Redis.

    python scripts/bench.py crash --trials 50
    python scripts/bench.py crash --trials 50 --parallel 4
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import redis.asyncio as aioredis
from sqlalchemy import func, select, text

from .. import llm
from ..config import Settings
from ..db import Base, Cadence, Thought, VoiceRow, make_engine, make_sessionmaker
from ..stream import Stream

VOICES = 11
NAMESPACE = "bench-crash"


class ScriptedProvider:
    """Answers standing and vote prompts after a short random delay; logs each answer."""

    def __init__(self, log_path: str | None, delay=(0.02, 0.08), seed: int = 0):
        self.log_path = log_path
        self.delay = delay
        self.rng = random.Random(seed)
        self.calls = 0

    async def complete(self, *, model, system, user, json=False, schema=None, temperature=0.8,
                       max_tokens=1024):
        await asyncio.sleep(self.rng.uniform(*self.delay))
        self.calls += 1
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write("x\n")
        if "First round: standing" in system:
            return _j({"weights": {f"v{i}": {"weight": 0.5, "why": "-"} for i in range(VOICES)}})
        return _j({"support": [1], "reason": "-"})


def _j(o) -> str:
    return json.dumps(o)


def settings_for(db_url: str, redis_url: str) -> Settings:
    return Settings(database_url=db_url, redis_url=redis_url,
                    listen_provider="scripted", listen_model="scripted",
                    speak_provider="scripted", speak_model="scripted",
                    room_dir=Path("/nonexistent-mind"), namespace=NAMESPACE,
                    run_senses=False, run_digest=False, run_secretary=False, run_investigator=False, run_memory=False,
                    pause_scale=0.0, _env_file=None)


async def _open(db_url, redis_url):
    engine = make_engine(db_url)
    r = aioredis.from_url(redis_url, decode_responses=True)
    return engine, r, Stream(make_sessionmaker(engine), r, window=60, namespace=NAMESPACE)


async def _reset(db_url, redis_url) -> None:
    engine, r, stream = await _open(db_url, redis_url)
    async with engine.begin() as conn:
        await conn.execute(text("DROP TABLE IF EXISTS thought_embeddings"))
        await conn.execute(text("DROP TABLE IF EXISTS checkpoints, checkpoint_blobs, "
                                "checkpoint_writes, checkpoint_migrations"))
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    async with stream.sessions() as s:
        for i in range(VOICES):
            s.add(VoiceRow(name=f"v{i}", text=f"**Wants** — v{i}."))
        await s.commit()
    await r.flushdb()
    await r.aclose()
    await engine.dispose()


async def child(db_url: str, redis_url: str, cadence_ids: str, log_path: str, seed: int) -> None:
    """Run the cadences from the start, side by side, while the discussion goes on; the
    parent kills this process mid-way."""
    from .. import cadence_graph

    llm.register_provider("scripted", lambda base_url, api_key: ScriptedProvider(log_path,
                                                                                  seed=seed))
    settings = settings_for(db_url, redis_url)
    engine, r, stream = await _open(db_url, redis_url)
    await cadence_graph.setup(db_url)
    Path(log_path + ".started").touch()  # start-up done; the parent's kill clock starts now
    ids = [int(x) for x in cadence_ids.split(",")]

    async def talk() -> None:
        i = 0
        while True:
            await stream.append(f"v{i % VOICES}", "voice", f"still talking {i}")
            i += 1
            await asyncio.sleep(0.02)

    talker = asyncio.create_task(talk()) if len(ids) > 1 else None
    await asyncio.gather(*(cadence_graph.start(stream, settings, cid, f"Which {cid}?", ["a", "b"],
                                               "bench") for cid in ids))
    if talker:
        talker.cancel()
    await cadence_graph.shutdown()


@dataclass
class CrashResult:
    trials: int = 0
    parallel: int = 1
    resumed_ok: int = 0
    snapshot_changed: int = 0
    talk_during_votes: list[int] = field(default_factory=list)
    killed_mid_run: int = 0
    duplicate_records: int = 0
    missing_votes: int = 0
    extra_calls: list[int] = field(default_factory=list)
    calls_before_kill: list[int] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)

    @property
    def avg_extra_calls(self) -> float:
        return sum(self.extra_calls) / len(self.extra_calls) if self.extra_calls else 0.0

    @property
    def mid_round(self) -> list[int]:
        """Extra calls in trials killed while a round was in progress (not on a boundary)."""
        if self.parallel > 1:
            return []
        return [e for e, c in zip(self.extra_calls, self.calls_before_kill)
                if c % VOICES != 0]


async def run(db_url: str, redis_url: str, trials: int = 50, seed: int = 0,
              kill_window: float = 0.6, parallel: int = 1) -> CrashResult:
    from .. import cadence, cadence_graph

    rng = random.Random(seed)
    await _reset(db_url, redis_url)
    settings = settings_for(db_url, redis_url)
    res = CrashResult(parallel=parallel)
    if parallel > 1:
        kill_window *= 1.5  # several cadences share the scripted model's pace
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "polyphony-crash"
    tmp.mkdir(parents=True, exist_ok=True)
    for t in range(trials):
        engine, r, stream = await _open(db_url, redis_url)
        as_of = await stream.last_seq()
        cids = [await cadence.create_cadence(stream, f"Which {k}?", ["a", "b"], "bench", "running",
                                             as_of) for k in range(parallel)]
        log_path = tmp / f"child-{t}.log"
        log_path.unlink(missing_ok=True)
        Path(str(log_path) + ".started").unlink(missing_ok=True)
        proc = subprocess.Popen(
            [sys.executable, "-m", "polyphony.benchmarks.crash", "child", db_url, redis_url,
             ",".join(map(str, cids)), str(log_path), str(seed * 1000 + t)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        started = Path(str(log_path) + ".started")
        while not started.exists() and proc.poll() is None:
            await asyncio.sleep(0.01)
        # one cadence takes ~0.3-0.6 s; kill anywhere in that span
        await asyncio.sleep(rng.uniform(0.0, kill_window))
        if proc.poll() is None:
            proc.send_signal(signal.SIGKILL)
            res.killed_mid_run += 1
        proc.wait()
        child_calls = len(log_path.read_text().splitlines()) if log_path.exists() else 0
        talked = await stream.last_seq() - as_of  # thoughts appended while the votes ran

        # restart: resume every cadence left running, like main.py on boot
        provider = ScriptedProvider(None, seed=t)
        llm.register_provider("scripted", lambda base_url, api_key: provider)
        await cadence_graph.setup(db_url)
        await cadence_graph.resume_unfinished(stream, settings)
        await cadence_graph.shutdown()

        all_ok = True
        for cid in cids:
            async with stream.sessions() as s:
                row = await s.get(Cadence, cid)
                records = await s.scalar(
                    select(func.count()).select_from(Thought)
                    .where(Thought.kind == "cadence",
                           Thought.meta["cadence_id"].as_integer() == cid))
            votes = (row.votes or {}) if row else {}
            snap_ok = row is not None and row.as_of_seq == as_of
            ok = row is not None and row.status == "resolved" and records == 1 \
                and len(votes) == VOICES and snap_ok
            res.duplicate_records += int(records > 1)
            res.missing_votes += int(len(votes) < VOICES)
            res.snapshot_changed += int(not snap_ok)
            if not ok:
                all_ok = False
                res.failures.append({"trial": t, "cadence": cid,
                                     "status": row.status if row else None,
                                     "records": records, "votes": len(votes)})
        res.trials += 1
        res.resumed_ok += int(all_ok)
        res.extra_calls.append(child_calls + provider.calls - 2 * VOICES * parallel)
        res.calls_before_kill.append(child_calls)
        if parallel > 1:
            res.talk_during_votes.append(talked)
        await r.aclose()
        await engine.dispose()
    return res


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "child":
    _, _, db, rd, cids, lp, sd = sys.argv
    asyncio.run(child(db, rd, cids, lp, int(sd)))
