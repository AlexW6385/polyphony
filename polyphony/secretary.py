"""The secretary: decides when to settle something by a vote, and what the options are.

An edge component like the digest, never a voice: it does not speak in the stream. It looks
at the discussion every `CHECK_EVERY` new thoughts, and once when the stream has been quiet
for `QUIET_SECONDS` after something new was said. Each check is one model call that reads
the stream and the votes already open, and answers whether a vote is due and, if so, the
question and its options (at least two) drawn from the discussion. With `decider` = "jev",
Jev first answers whether a vote is due, and only a yes reaches the model that drafts it.
It also reads every voice's latest listen: each voice can say it wants a vote now, and when
at least `motion_share` (two thirds) of them do, the secretary looks at once. The call stays
the secretary's: it weighs their wish against whether the discussion has prepared a real
choice. The prompt depends on why it is looking: mid-discussion it only calls a vote that is
clearly due; after the stream has gone quiet the discussion is over, so it calls one unless
there is truly nothing to decide.

Votes do not stop the discussion, and several can be open at once (up to
`max_open_votes`). Each runs as its own cadence (cadence.py), pinned to the thought it was
called at, and its result lands in the stream when it is done; voices treat a decided
cadence as settled. The secretary never calls a second vote on a question already open.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from . import cadence_graph, jev, llm, prompts
from .cadence import create_cadence, get_cadence, open_cadences
from .config import Settings
from .digest import quiet_for
from .frame import get_frame, role_text
from .stream import Stream
from .voice import load_voice_specs

log = logging.getLogger(__name__)

CHECK_EVERY = 5  # new thoughts since the last check
QUIET_SECONDS = 30.0  # quiet this long after something new -> check once
TICK_SECONDS = 3.0
TALK = {"voice", "convener", "world", "report"}  # what counts as discussion (not votes or digests)


class Secretary:
    def __init__(self, stream: Stream, settings: Settings):
        self.stream = stream
        self.settings = settings
        self._opening = asyncio.Lock()  # one decision to open a vote at a time
        self._votes: set[asyncio.Task] = set()
        # Last thought each kind of check has covered. Kept apart so a mid-discussion check
        # that declines does not use up the check once the stream falls quiet.
        self._counted_seq: int | None = None
        self._quiet_seq: int | None = None
        self._motion_seq: int | None = None

    async def tick(self) -> bool:
        """Check the discussion if it is due. Returns True if a check ran.

        A vote the check opens runs in the background, so the secretary keeps watching (and can
        open another vote on a different question) while it runs.
        """
        talk = [t for t in await self.stream.recent() if t["kind"] in TALK]
        if not talk:
            return False
        last = talk[-1]["seq"]
        if self._counted_seq is None:  # just started: don't revisit what came before
            self._counted_seq = self._quiet_seq = self._motion_seq = last
            return False
        want, voices = await self.support(after=self._motion_seq)
        if voices and want / voices >= self.settings.motion_share and want >= 2:
            when = "motion"  # enough voices asked for a vote since the last look
        elif len([t for t in talk if t["seq"] > self._counted_seq]) >= CHECK_EVERY:
            when = "count"
        elif any(t["kind"] == "voice" and t["seq"] > self._quiet_seq for t in talk):
            q = await quiet_for(self.stream)
            if q is None or q[0] < QUIET_SECONDS:
                return False
            when = "quiet"
        else:
            return False
        self._counted_seq = self._motion_seq = last
        if when == "quiet":
            self._quiet_seq = last
        await self.check(when, wait=False)
        return True

    async def support(self, after: int | None = None) -> tuple[int, int]:
        """How many voices' latest listen asks for a vote, of all voices that have listened.

        With `after`, only listens to thoughts after that seq count as asking, so a call the
        secretary has already weighed does not keep firing.
        """
        latest = await self.stream.listens_latest()
        voices = {s.name for s in await load_voice_specs(self.stream.sessions, self.settings)}
        want = sum(1 for n, l in latest.items() if n in voices and l.get("want_vote")
                   and (after is None or (l.get("trigger_seq") or 0) > after))
        return want, len(voices)

    async def check(self, when: str = "quiet", wait: bool = True) -> dict[str, Any] | None:
        """Ask the model whether a vote is due; if so, open it.

        `when` is "motion" (enough voices asked for a vote), "count" (every CHECK_EVERY
        thoughts, mid-discussion) or "quiet" (the discussion is over). With `wait` the call returns the finished cadence; otherwise it
        returns the cadence as opened and the vote runs in the background.
        """
        open_votes = await open_cadences(self.stream)
        if len(open_votes) >= self.settings.max_open_votes:
            return None
        as_of = await self.stream.last_seq()
        frame = await get_frame(self.stream.sessions)
        recent = prompts.cache_window(await self.stream.until(as_of))
        if jev.enabled(self.settings):
            # Jev answers whether a vote is due; only a yes goes on to the speak model, which
            # drafts the question and options.
            try:
                p = await jev.vote_due(self.settings,
                                       jev.state(frame, recent, tz=self.settings.timezone),
                                       prompts.SECRETARY_WHEN[when])
            except Exception as e:
                (log.debug if jev.cooling_down() else log.warning)(
                    "secretary: Jev failed, asking the speak model: %s", e)
            else:
                if p < self.settings.jev_secretary_threshold:
                    log.info("secretary (%s): no vote now (jev p=%.2f)", when, p)
                    return None
        want, voices = await self.support()
        user = prompts.render(recent, [], {}, [], None, tz=self.settings.timezone,
                              extra=prompts.open_votes_block(open_votes, want, voices))
        reply = await llm.complete_json(self.settings.speak_tier, prompts.secretary_system(
                                            frame, when, role_text(self.settings.role_file("secretary"))),
                                        user, schema=prompts.SECRETARY_SCHEMA, temperature=0.2,
                                        tier_name="speak", purpose="secretary")
        question = str(reply.get("question") or "").strip()
        options = [str(o).strip() for o in (reply.get("options") or []) if str(o).strip()]
        if not reply.get("call_vote") or not question or len(options) < 2:
            log.info("secretary (%s): no vote now", when)
            return None
        async with self._opening:
            # Checked again under the lock: another check may have opened votes meanwhile.
            open_votes = await open_cadences(self.stream)
            if len(open_votes) >= self.settings.max_open_votes:
                return None
            if any(_same(question, v["resolution"]) for v in open_votes):
                log.info("secretary (%s): %r is already being voted on", when, question)
                return None
            log.info("secretary (%s): vote on %r with %d options", when, question, len(options))
            cid = await create_cadence(self.stream, question, options, "secretary", "running", as_of)
        if wait:
            await cadence_graph.start(self.stream, self.settings, cid, question, options, "secretary")
            return await get_cadence(self.stream, cid)
        task = asyncio.create_task(
            cadence_graph.start(self.stream, self.settings, cid, question, options, "secretary"),
            name=f"cadence-{cid}")
        self._votes.add(task)
        task.add_done_callback(self._votes.discard)
        return await get_cadence(self.stream, cid)

    async def settle(self) -> None:
        """Wait for every vote this secretary opened to finish (tests, shutdown)."""
        while self._votes:
            await asyncio.gather(*list(self._votes), return_exceptions=True)

    async def run(self) -> None:
        try:
            while True:
                await asyncio.sleep(TICK_SECONDS)
                try:
                    await self.tick()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    log.exception("secretary failed")
                    await asyncio.sleep(30)
        finally:
            # Stopping cancels the votes in flight; they stay `running` and resume on start.
            for t in list(self._votes):
                t.cancel()
            await asyncio.gather(*self._votes, return_exceptions=True)


def _same(a: str, b: str) -> bool:
    """Two vote questions that are the same once case, spacing and punctuation are ignored."""
    norm = lambda s: "".join(ch for ch in s.casefold() if ch.isalnum())
    return norm(a) == norm(b)
