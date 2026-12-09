"""The stream: the only shared thing.

PostgreSQL decides the order of record (`seq`). Redis holds a cache of the
recent window, the sets of voices currently listening and forming, every voice's latest
listen, and the pub/sub channels that wake voices up. Nothing here is held
in process memory, so voices can live in separate processes later.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import redis.asyncio as aioredis
from sqlalchemy import desc, func, insert, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from .db import AppSetting, Listen, Thought

log = logging.getLogger(__name__)

# Every key is `<namespace>:<suffix>`; the namespace isolates evals and the
# simulator from a live stream sharing the same Redis.
K_THOUGHTS = "thoughts"  # pub/sub; payload = thought JSON
K_RECENT = "recent"  # sorted set of thought JSON scored by seq, trimmed to the window
K_FORMING = "forming"  # set of voice names currently composing
K_LISTENING = "listening"  # set of voice names deciding right now whether to speak
K_MEMORY = "memory:"  # + tail seq of the shown window -> cached memory recall JSON
K_LISTEN = "listen:"  # + voice name -> latest listen JSON
K_CONTROL = "control"  # pub/sub; {"voices"|"senses"|"frame": "changed"}
K_CADENCE = "cadence:running"  # set while a cadence is running (with a TTL)
APPEND_LOCK = 0x706F6C79  # advisory lock key that orders appends ("poly")
PAUSED_ROW = "paused"  # app_settings row: kept in PostgreSQL so it survives a Redis wipe

KINDS = {"voice", "convener", "world", "cadence", "digest", "report"}
# Older names for a thought from the convener, and for its author.
ALIASES = {"person": "convener", "theme": "convener", "conscious": "convener"}
AUTHOR_ALIASES = {"person": "convener", "conscious": "convener"}


class Stream:
    def __init__(self, sessions: async_sessionmaker, redis: aioredis.Redis, window: int = 40,
                 namespace: str = "polyphony", ordered: bool = True):
        self.sessions = sessions
        self.ordered = ordered  # False only to measure the old behaviour
        self.redis = redis
        self.window = window
        self.namespace = namespace

    def redis_key(self, suffix: str) -> str:
        return f"{self.namespace}:{suffix}"

    # ---------------------------------------------------------------- thoughts

    async def append(
        self,
        author: str,
        kind: str,
        content: str,
        mood: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Commit to PostgreSQL first (that assigns `seq`), then cache + publish."""
        kind = ALIASES.get(kind, kind)
        author = AUTHOR_ALIASES.get(author, author)
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        if not self.ordered:
            thought = await self._insert_unordered(author, kind, content, mood, meta)
            await self._publish(thought)
            return thought
        # Ordered append. A sequence alone is not enough: with concurrent writers,
        # seq 6 can commit (and reach Redis) before seq 5, so a voice reading the
        # window in between sees 6 without 5, and 5 later appears "in the past".
        # One session-level advisory lock spans assign-seq, commit and the Redis
        # push, so commit order == seq order == visibility order. Appends are a few
        # per second at most; serializing them costs nothing that matters.
        engine = self.sessions.kw["bind"]
        async with engine.connect() as conn:
            await conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": APPEND_LOCK})
            try:  # session-level lock: it outlives the insert's commit
                row = (await conn.execute(
                    insert(Thought).values(author=author, kind=kind, content=content,
                                           mood=mood, meta=meta)
                    .returning(*Thought.__table__.columns))).mappings().one()
                await conn.commit()
                thought = Thought(**row).to_dict()
                await self._publish(thought)
            finally:
                await conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": APPEND_LOCK})
                await conn.commit()
        return thought

    async def _insert_unordered(self, author, kind, content, mood, meta) -> dict[str, Any]:
        """The original append: the sequence assigns `seq`, nothing orders commits."""
        async with self.sessions() as s:
            t = Thought(author=author, kind=kind, content=content, mood=mood, meta=meta)
            s.add(t)
            await s.commit()
            await s.refresh(t)
            return t.to_dict()

    async def _publish(self, thought: dict[str, Any]) -> None:
        payload = json.dumps(thought)
        # A sorted set scored by seq, so trimming drops the oldest *seq*.
        async with self.redis.pipeline(transaction=False) as p:
            p.zadd(self.redis_key(K_RECENT), {payload: thought["seq"]})
            p.zremrangebyrank(self.redis_key(K_RECENT), 0, -self.window - 1)
            p.publish(self.redis_key(K_THOUGHTS), payload)
            await p.execute()

    async def recent(self) -> list[dict[str, Any]]:
        """The recent window, ordered by `seq` (pushes can land out of order)."""
        raw = await self.redis.zrange(self.redis_key(K_RECENT), 0, -1)
        if not raw:
            return await self._refill()
        by_seq = {t["seq"]: t for t in map(json.loads, raw)}
        return [by_seq[k] for k in sorted(by_seq)][-self.window :]

    async def until(self, seq: int) -> list[dict[str, Any]]:
        """The window as it stood when `seq` was the newest thought, from PostgreSQL.

        A vote reads the stream through this, so what is said while it runs (or after a
        crash, before it resumes) never changes what it was based on.
        """
        async with self.sessions() as s:
            rows = (await s.scalars(select(Thought).where(Thought.seq <= seq)
                                    .order_by(desc(Thought.seq)).limit(self.window))).all()
        return [r.to_dict() for r in reversed(rows)]

    async def last_seq(self) -> int:
        async with self.sessions() as s:
            return int(await s.scalar(select(func.coalesce(func.max(Thought.seq), 0))))

    async def _refill(self) -> list[dict[str, Any]]:
        async with self.sessions() as s:
            rows = (
                await s.scalars(select(Thought).order_by(desc(Thought.seq)).limit(self.window))
            ).all()
        thoughts = [r.to_dict() for r in reversed(rows)]
        if thoughts:
            async with self.redis.pipeline(transaction=True) as p:
                p.zadd(self.redis_key(K_RECENT), {json.dumps(t): t["seq"] for t in thoughts})
                p.zremrangebyrank(self.redis_key(K_RECENT), 0, -self.window - 1)
                await p.execute()
        return thoughts

    async def strays(self, before_seq: int, n: int) -> list[dict[str, Any]]:
        """A few random older thoughts, for free association."""
        if n <= 0 or before_seq <= 1:
            return []
        async with self.sessions() as s:
            rows = (
                await s.scalars(
                    select(Thought)
                    .where(Thought.seq < before_seq)
                    .order_by(func.random())
                    .limit(n)
                )
            ).all()
        return sorted((r.to_dict() for r in rows), key=lambda t: t["seq"])

    async def thoughts(self, after: int = 0, limit: int = 200) -> list[dict[str, Any]]:
        async with self.sessions() as s:
            rows = (
                await s.scalars(
                    select(Thought).where(Thought.seq > after).order_by(Thought.seq).limit(limit)
                )
            ).all()
        return [r.to_dict() for r in rows]

    async def subscribe(self, ready: asyncio.Event | None = None) -> AsyncIterator[dict[str, Any]]:
        """Yield every new thought as it is appended (any process).

        `ready` is set once the subscription is live, so callers can be sure
        nothing appended after that point is missed.
        """
        pubsub = self.redis.pubsub()
        await pubsub.subscribe(self.redis_key(K_THOUGHTS))
        if ready is not None:
            ready.set()
        try:
            async for msg in pubsub.listen():
                if msg.get("type") == "message":
                    yield json.loads(msg["data"])
        finally:
            await pubsub.unsubscribe(self.redis_key(K_THOUGHTS))
            await pubsub.aclose()

    # ---------------------------------------------------------------- listens

    async def record_listen(self, voice: str, trigger_seq: int, decision: dict[str, Any]) -> dict:
        async with self.sessions() as s:
            row = Listen(
                voice=voice,
                trigger_seq=trigger_seq,
                speak=bool(decision.get("speak")),
                mood=str(decision.get("mood") or "")[:80],
                reason=str(decision.get("reason") or ""),
                pause_seconds=float(decision.get("pause_seconds") or 0),
                want_vote=bool(decision.get("want_vote")),
                ask=str(decision.get("ask") or ""),
            )
            s.add(row)
            await s.commit()
            await s.refresh(row)
            d = row.to_dict()
        await self.redis.set(self.redis_key(K_LISTEN) + voice, json.dumps(d))
        return d

    async def listens_latest(self) -> dict[str, dict[str, Any]]:
        """Every voice's latest listen, keyed by voice name."""
        keys = [k async for k in self.redis.scan_iter(match=self.redis_key(K_LISTEN) + "*")]
        if not keys:
            return {}
        values = await self.redis.mget(keys)
        out = {}
        for v in values:
            if v:
                d = json.loads(v)
                out[d["voice"]] = d
        return dict(sorted(out.items()))

    async def listens(self, limit: int = 100) -> list[dict[str, Any]]:
        async with self.sessions() as s:
            rows = (await s.scalars(select(Listen).order_by(desc(Listen.id)).limit(limit))).all()
        return [r.to_dict() for r in rows]

    async def forget_voice(self, voice: str) -> None:
        await self.redis.delete(self.redis_key(K_LISTEN) + voice)
        await self.redis.srem(self.redis_key(K_FORMING), voice)
        await self.redis.srem(self.redis_key(K_LISTENING), voice)

    # ---------------------------------------------------------------- listening

    async def set_listening(self, voice: str, on: bool) -> None:
        """A voice is listening from the moment it starts reading until its decision lands.

        Others see it, so two voices waking together know that someone else is deciding too.
        """
        if on:
            await self.redis.sadd(self.redis_key(K_LISTENING), voice)
        else:
            await self.redis.srem(self.redis_key(K_LISTENING), voice)

    async def listening(self) -> list[str]:
        return sorted(await self.redis.smembers(self.redis_key(K_LISTENING)))

    # ---------------------------------------------------------------- forming

    async def set_forming(self, voice: str, on: bool) -> None:
        if on:
            await self.redis.sadd(self.redis_key(K_FORMING), voice)
        else:
            await self.redis.srem(self.redis_key(K_FORMING), voice)

    async def forming(self) -> list[str]:
        return sorted(await self.redis.smembers(self.redis_key(K_FORMING)))

    # ---------------------------------------------------------------- control

    async def publish_control(self, what: str) -> None:
        await self.redis.publish(self.redis_key(K_CONTROL), json.dumps({what: "changed"}))

    async def paused(self) -> bool:
        async with self.sessions() as s:
            row = await s.get(AppSetting, PAUSED_ROW)
        return bool(row and (row.value or {}).get("on"))

    async def set_paused(self, on: bool) -> None:
        """Stop or restart every voice, sense and background component, in any process.

        The flag lives in PostgreSQL, not Redis: Redis has no volume, so `docker compose
        down` would forget it and everything would start running on the next `up`.
        """
        async with self.sessions() as s:
            row = await s.get(AppSetting, PAUSED_ROW)
            if row is None:
                s.add(AppSetting(key=PAUSED_ROW, value={"on": on}))
            else:
                row.value = {"on": on}
            await s.commit()
        if on:
            # A cadence cut off mid-way would otherwise hold voices back until its TTL.
            async for k in self.redis.scan_iter(match=self.redis_key(K_CADENCE) + ":*", count=100):
                await self.redis.delete(k)
            await self.redis.delete(self.redis_key(K_FORMING), self.redis_key(K_LISTENING))
        await self.publish_control("paused")

    async def cadence_running(self) -> bool:
        async for _ in self.redis.scan_iter(match=self.redis_key(K_CADENCE) + ":*", count=100):
            return True
        return False

    async def set_cadence_running(self, cadence_id: int, on: bool, ttl: int = 900) -> None:
        """One key per running cadence; the TTL means a crash can't freeze the mind."""
        key = f"{self.redis_key(K_CADENCE)}:{cadence_id}"
        if on:
            await self.redis.set(key, "1", ex=ttl)
        else:
            await self.redis.delete(key)
