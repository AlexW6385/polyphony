"""Ordering under concurrent appends: do readers ever see a thought "in the past"?

Writers (one per voice) append concurrently while readers keep polling the
recent window, as listening voices do. A reader records the highest seq it has
seen. If a later read shows a thought with a lower seq that it had never seen,
that thought arrived out of order: the reader had already acted on a window
that was missing it. We count those late arrivals, with ordered appends
(the default) and with the old unordered append.

No model calls; needs PostgreSQL and Redis.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field

import redis.asyncio as aioredis
from sqlalchemy import select, text

from ..db import Base, Thought, make_engine, make_sessionmaker
from ..stream import Stream


@dataclass
class OrderingResult:
    ordered: bool
    writers: int
    appends: int
    reads: int = 0
    late_arrivals: int = 0
    readers_affected: int = 0
    seq_gaps: int = 0
    seconds: float = 0.0
    per_reader: list[int] = field(default_factory=list)


async def _reset(engine, r: aioredis.Redis) -> None:
    async with engine.begin() as conn:
        await conn.execute(text("DROP TABLE IF EXISTS thought_embeddings"))
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    await r.flushdb()


async def run(db_url: str, redis_url: str, *, ordered: bool, writers: int = 11,
              per_writer: int = 60, readers: int = 11, window: int = 60,
              seed: int = 0) -> OrderingResult:
    rng = random.Random(seed)
    engine = make_engine(db_url)
    r = aioredis.from_url(redis_url, decode_responses=True)
    await _reset(engine, r)
    stream = Stream(make_sessionmaker(engine), r, window=window, namespace="bench-ordering",
                    ordered=ordered)
    res = OrderingResult(ordered=ordered, writers=writers, appends=writers * per_writer)
    done = asyncio.Event()

    async def writer(i: int) -> None:
        for n in range(per_writer):
            await stream.append(f"v{i}", "voice", f"v{i} thought {n}")
            await asyncio.sleep(rng.random() * 0.004)

    async def reader() -> int:
        seen: set[int] = set()
        high = 0
        late = 0
        while True:
            finished = done.is_set()
            window_now = await stream.recent()
            res.reads += 1
            for t in window_now:
                s = t["seq"]
                if s in seen:
                    continue
                if s < high:
                    late += 1
                seen.add(s)
                high = max(high, s)
            if finished:
                return late
            await asyncio.sleep(0)

    t0 = time.perf_counter()
    reader_tasks = [asyncio.create_task(reader()) for _ in range(readers)]
    await asyncio.gather(*[writer(i) for i in range(writers)])
    done.set()
    res.per_reader = await asyncio.gather(*reader_tasks)
    res.seconds = time.perf_counter() - t0
    res.late_arrivals = sum(res.per_reader)
    res.readers_affected = sum(1 for x in res.per_reader if x)

    async with stream.sessions() as s:
        seqs = sorted((await s.scalars(select(Thought.seq))).all())
    res.seq_gaps = sum(1 for a, b in zip(seqs, seqs[1:]) if b != a + 1)
    await r.flushdb()
    await r.aclose()
    await engine.dispose()
    return res


async def throughput(db_url: str, redis_url: str, *, ordered: bool, writers: int = 11,
                     per_writer: int = 60) -> float:
    """Appends per second with `writers` concurrent writers and no readers."""
    engine = make_engine(db_url)
    r = aioredis.from_url(redis_url, decode_responses=True)
    await _reset(engine, r)
    stream = Stream(make_sessionmaker(engine), r, window=60, namespace="bench-throughput",
                    ordered=ordered)

    async def writer(i: int) -> None:
        for n in range(per_writer):
            await stream.append(f"v{i}", "voice", f"v{i} thought {n}")

    t0 = time.perf_counter()
    await asyncio.gather(*[writer(i) for i in range(writers)])
    rate = writers * per_writer / (time.perf_counter() - t0)
    await r.flushdb()
    await r.aclose()
    await engine.dispose()
    return rate
