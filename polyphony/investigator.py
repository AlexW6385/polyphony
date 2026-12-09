"""The investigator: does the legwork a voice asks for, and reports back to the stream.

A functional role, like the secretary, never a voice: it does not take part in the
discussion. Any voice can hand it a task when it listens (the `ask` field: look something
up, check a claim, compare options, work something out). The task is queued in PostgreSQL;
the investigator runs up to `investigator_parallel` tasks at once, each a speak-tier call
with web search over the stream as it stood when the task was asked, and appends the result
as a `report` thought that names who asked. Voices wake on it like on any other thought.

    voice listen --ask--> investigations (queued) --> investigator --> [report] in the stream

Crash safety mirrors the cadence: a task is claimed with SKIP LOCKED, so several workers
never run the same one; a task left `running` by a crash is queued again on start; and the
report is appended before the task is marked done, with a check for an existing report, so
a crash in between neither loses nor duplicates it. One open task per voice at a time, and
a task already open (same text) is not queued twice.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, update

from . import llm, prompts
from .config import Settings
from .db import Investigation, Thought
from .frame import get_frame, role_text
from .stream import Stream

log = logging.getLogger(__name__)

AUTHOR = "investigator"
POLL_SECONDS = 2.0
MAX_ATTEMPTS = 3
OPEN = ("queued", "running")


def _norm(s: str) -> str:
    return "".join(ch for ch in s.casefold() if ch.isalnum())


async def request(stream: Stream, voice: str, task: str, as_of_seq: int) -> int | None:
    """Queue a task from `voice`. Returns its id, or None if it was not queued."""
    task = task.strip()
    if not task:
        return None
    async with stream.sessions() as s:
        open_rows = (await s.scalars(select(Investigation)
                                     .where(Investigation.status.in_(OPEN)))).all()
        if any(r.requested_by == voice for r in open_rows):
            return None  # one open task per voice
        if any(_norm(r.request) == _norm(task) for r in open_rows):
            return None  # someone already asked for this
        row = Investigation(requested_by=voice, request=task, as_of_seq=as_of_seq,
                            status="queued")
        s.add(row)
        await s.commit()
        await s.refresh(row)
        log.info("investigator: %s asked %r (#%d)", voice, task, row.id)
        return row.id


async def open_tasks(stream: Stream) -> list[dict[str, Any]]:
    async with stream.sessions() as s:
        rows = (await s.scalars(select(Investigation).where(Investigation.status.in_(OPEN))
                                .order_by(Investigation.id))).all()
        return [r.to_dict() for r in rows]


async def requeue_running(stream: Stream) -> int:
    """On start: a task a crash left `running` goes back to the queue."""
    async with stream.sessions() as s:
        res = await s.execute(update(Investigation).where(Investigation.status == "running")
                              .values(status="queued"))
        await s.commit()
        return res.rowcount or 0


async def _claim(stream: Stream) -> dict[str, Any] | None:
    async with stream.sessions() as s:
        row = await s.scalar(select(Investigation).where(Investigation.status == "queued")
                             .order_by(Investigation.id).limit(1)
                             .with_for_update(skip_locked=True))
        if row is None:
            return None
        row.status = "running"
        row.attempts = (row.attempts or 0) + 1
        await s.commit()
        return row.to_dict()


async def _existing_report(stream: Stream, task_id: int) -> int | None:
    async with stream.sessions() as s:
        return await s.scalar(select(Thought.seq).where(
            Thought.kind == "report", Thought.meta["investigation_id"].as_integer() == task_id)
            .limit(1))


async def _finish(stream: Stream, task_id: int, status: str, report_seq: int | None) -> None:
    async with stream.sessions() as s:
        row = await s.get(Investigation, task_id)
        row.status = status
        row.report_seq = report_seq
        row.finished_at = datetime.now(UTC)
        await s.commit()


async def run_task(stream: Stream, settings: Settings, task: dict[str, Any]) -> int | None:
    """Do one claimed task and report it. Returns the report's seq."""
    tid = task["id"]
    seq = await _existing_report(stream, tid)
    if seq is None:
        frame = await get_frame(stream.sessions)
        recent = prompts.cache_window(await stream.until(task["as_of_seq"]))
        user = prompts.render(recent, [], {}, [], None, tz=settings.timezone,
                              extra=prompts.investigation_block(task["requested_by"],
                                                                task["request"]))
        text = await llm.complete_text(settings.speak_tier, prompts.investigator_system(
                                           frame, role_text(settings.role_file("investigator"))),
                                       user, tier_name="speak", purpose="investigator",
                                       web_search=True)
        text = (text or "").strip() or "(nothing found)"
        meta = {"investigation_id": tid, "requested_by": task["requested_by"],
                "request": task["request"]}
        t = await stream.append(AUTHOR, "report", text, meta=meta)
        seq = t["seq"]
    await _finish(stream, tid, "done", seq)  # reported first, marked done last
    return seq


class Investigator:
    def __init__(self, stream: Stream, settings: Settings):
        self.stream = stream
        self.settings = settings

    async def _work(self, task: dict[str, Any]) -> None:
        try:
            await run_task(self.stream, self.settings, task)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("investigator: task #%d failed", task["id"])
            status = "failed" if task["attempts"] >= MAX_ATTEMPTS else "queued"
            await _finish(self.stream, task["id"], status, None)

    async def run(self) -> None:
        await requeue_running(self.stream)
        running: set[asyncio.Task] = set()
        try:
            while True:
                while len(running) < max(1, self.settings.investigator_parallel):
                    task = await _claim(self.stream)
                    if task is None:
                        break
                    t = asyncio.create_task(self._work(task), name=f"investigation-{task['id']}")
                    running.add(t)
                    t.add_done_callback(running.discard)
                await asyncio.sleep(POLL_SECONDS)
        finally:
            for t in list(running):
                t.cancel()
            await asyncio.gather(*running, return_exceptions=True)
