"""The cadence procedure as a LangGraph workflow with a checkpointer.

    prepare -> standing (one task per voice) -> weights -> vote (one task per voice)
            -> tally -> record

- Standing and vote go to Jev when `decider` is "jev" (falling back to the listen model).
- Every step is checkpointed (PostgreSQL in production, memory in tests), keyed
  by thread `cadence-<id>`. Each voice's answer in a round is its own task, so
  its result is saved the moment it arrives: after a crash or restart,
  `resume_unfinished()` continues every running cadence and asks only the
  voices that had not answered yet, not the whole round again.
- Several cadences can run at once, while the discussion goes on. Each reads the
  stream only up to the thought it was called at (`as_of_seq`, fixed in `prepare`),
  so neither the ongoing talk nor a resume changes what it votes on.
- `record` is idempotent: if the crash came after the result thought was
  appended but before the checkpoint saw it, the resumed run finds that thought
  and does not append a second one.

LangGraph is used here because this is a fixed, multi-step, stateful
procedure. It never coordinates the voices themselves.
"""

from __future__ import annotations

import asyncio
import logging
import operator
from datetime import UTC, datetime
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from sqlalchemy import select

from . import jev, prompts
from .cadence import (
    _normalize_vote,
    ask,
    ask_jev,
    average_weights,
    get_cadence,
    set_fields,
    snapshot,
    summarize,
    tally,
)
from .config import Settings
from .db import Cadence, Thought
from .frame import get_frame
from .stream import Stream
from .voice import load_voice_specs

log = logging.getLogger(__name__)


class CadenceState(TypedDict, total=False):
    cadence_id: int
    question: str
    options: list[str]
    called_by: str
    as_of_seq: int | None
    names: list[str]
    voice: str  # set only in the per-voice tasks
    proposals: Annotated[dict[str, Any], operator.or_]  # merged across per-voice tasks
    weights: dict[str, float]
    votes: Annotated[dict[str, dict[str, str]], operator.or_]
    result: dict[str, Any]
    recorded: bool


# One checkpointer per process. main.py installs a PostgreSQL one; tests and
# anything that never calls `setup()` get an in-memory one.
_checkpointer: Any = InMemorySaver()
_pg_cm: Any = None


async def setup(database_url: str) -> None:
    """Use a PostgreSQL checkpointer in the same database. Falls back to memory."""
    global _checkpointer, _pg_cm
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        conninfo = database_url.replace("postgresql+asyncpg://", "postgresql://")
        _pg_cm = AsyncPostgresSaver.from_conn_string(conninfo)
        saver = await _pg_cm.__aenter__()
        await saver.setup()
        _checkpointer = saver
        log.info("cadence checkpoints in PostgreSQL")
    except Exception as e:
        log.warning("cadence checkpoints in memory only (%s)", e)
        _checkpointer = InMemorySaver()
        _pg_cm = None


async def shutdown() -> None:
    global _pg_cm
    if _pg_cm is not None:
        await _pg_cm.__aexit__(None, None, None)
        _pg_cm = None


def _config(cadence_id: int) -> dict[str, Any]:
    return {"configurable": {"thread_id": f"cadence-{cadence_id}"}}


def build(stream: Stream, settings: Settings):
    async def spec_for(name: str):
        for s in await load_voice_specs(stream.sessions, settings):
            if s.name == name:
                return s
        return None  # removed mid-cadence: counts as no answer

    async def prepare(state: CadenceState) -> CadenceState:
        specs = await load_voice_specs(stream.sessions, settings)
        async with stream.sessions() as s:
            row = await s.get(Cadence, state["cadence_id"])
        return {"names": [s.name for s in specs], "as_of_seq": row.as_of_seq if row else None}

    def fan_out(node: str):
        def route(state: CadenceState) -> list[Send]:
            return [Send(node, {**state, "voice": n}) for n in state["names"]]
        return route

    async def standing_one(state: CadenceState) -> CadenceState:
        name, q, opts, names = state["voice"], state["question"], state["options"], state["names"]
        s = await spec_for(name)
        if s is None:
            return {"proposals": {name: None}}
        frame = await get_frame(stream.sessions)
        recent = await snapshot(stream, state.get("as_of_seq"))
        if jev.enabled(settings):
            a = await ask_jev(settings, frame, s,
                              lambda st: jev.standing(settings, st, s.name, q, opts, names),
                              "standing", recent)
            if a is not None:
                return {"proposals": {name: a}}
        a = await ask(settings, s, "listen", prompts.standing_system(frame, q, opts, names),
                      "standing", recent)
        return {"proposals": {name: a}}

    async def weights(state: CadenceState) -> CadenceState:
        proposals = [state["proposals"].get(n) for n in state["names"]]
        w = average_weights(state["names"], proposals)
        await set_fields(stream, state["cadence_id"],
                         weights={"final": w, "proposals": state["proposals"]})
        return {"weights": w}

    async def vote_one(state: CadenceState) -> CadenceState:
        name, q, opts, w = state["voice"], state["question"], state["options"], state["weights"]
        s = await spec_for(name)
        if s is None:  # a voice removed mid-cadence does not count
            return {"votes": {name: _normalize_vote(None, opts)}}
        frame = await get_frame(stream.sessions)
        recent = await snapshot(stream, state.get("as_of_seq"))
        a = None
        if jev.enabled(settings):
            a = await ask_jev(settings, frame, s,
                              lambda st: jev.vote(settings, st, s.name, q, opts, w), "vote",
                              recent)
        if a is None:
            a = await ask(settings, s, "listen", prompts.vote_system(frame, q, opts, w), "vote",
                          recent, schema=prompts.VOTE_SCHEMA)
        return {"votes": {name: _normalize_vote(a, opts)}}

    async def count(state: CadenceState) -> CadenceState:
        votes = {n: state["votes"].get(n, _normalize_vote(None, state["options"]))
                 for n in state["names"]}
        result = tally(state["weights"], votes, state["options"])
        await set_fields(stream, state["cadence_id"], votes=votes, result=result)
        return {"votes": votes, "result": result}

    async def record(state: CadenceState) -> CadenceState:
        cid = state["cadence_id"]
        await stream.set_cadence_running(cid, False)
        # Append first, mark resolved last: a crash in between leaves the cadence
        # "running", so the restart resumes it and finds the thought already there.
        if not await _recorded(stream, cid):
            content = summarize(state["question"], state["options"], state["weights"],
                                state["votes"], state["result"])
            meta = {"cadence_id": cid, "question": state["question"], "options": state["options"],
                    "called_by": state["called_by"], "weights": state["weights"],
                    "votes": state["votes"], "result": state["result"]}
            await stream.append("cadence", "cadence", content, meta=meta)
        await set_fields(stream, cid, status="resolved", resolved_at=datetime.now(UTC))
        return {"recorded": True}

    g = StateGraph(CadenceState)
    for name, fn in [("prepare", prepare), ("standing", standing_one), ("weights", weights),
                     ("vote", vote_one), ("tally", count), ("record", record)]:
        g.add_node(name, fn)
    g.add_edge(START, "prepare")
    g.add_conditional_edges("prepare", fan_out("standing"), ["standing"])
    g.add_edge("standing", "weights")
    g.add_conditional_edges("weights", fan_out("vote"), ["vote"])
    g.add_edge("vote", "tally")
    g.add_edge("tally", "record")
    g.add_edge("record", END)
    return g.compile(checkpointer=_checkpointer)


async def _recorded(stream: Stream, cadence_id: int) -> bool:
    async with stream.sessions() as s:
        found = await s.scalar(
            select(Thought.seq).where(Thought.kind == "cadence",
                                      Thought.meta["cadence_id"].as_integer() == cadence_id)
            .limit(1))
    return found is not None


async def _empty(stream: Stream, settings: Settings, cadence_id: int) -> bool:
    if await load_voice_specs(stream.sessions, settings):
        return False
    result = {"shares": [], "winner": None, "decided": False}
    await set_fields(stream, cadence_id, status="resolved", weights={}, votes={}, result=result,
                     resolved_at=datetime.now(UTC))
    return True


async def start(stream: Stream, settings: Settings, cadence_id: int, question: str,
                options: list[str], called_by: str) -> None:
    if await _empty(stream, settings, cadence_id):
        return
    await stream.set_cadence_running(cadence_id, True)
    try:
        await build(stream, settings).ainvoke(
            {"cadence_id": cadence_id, "question": question, "options": options,
             "called_by": called_by},
            _config(cadence_id),
        )
    finally:
        c = await get_cadence(stream, cadence_id)
        if c and c["status"] != "running":
            await stream.set_cadence_running(cadence_id, False)


async def resume(stream: Stream, settings: Settings, cadence_id: int) -> None:
    """Continue a cadence from its last checkpoint, after a crash or restart."""
    graph = build(stream, settings)
    snap = await graph.aget_state(_config(cadence_id))
    if not snap or not snap.values:
        # Crashed after the cadence row was created but before the first
        # checkpoint: nothing to resume from, so run it from the start.
        async with stream.sessions() as s:
            row = await s.get(Cadence, cadence_id)
        if row is None or row.status != "running":
            return
        await start(stream, settings, cadence_id, row.resolution, row.options, row.proposed_by)
        return
    if not snap.next and not snap.tasks:
        return  # reached the end
    # `next` alone is not enough: when every task of a step has saved its answer (pending
    # writes) but the crash came before the step's checkpoint, `next` is empty while the
    # step's tasks are still there. Invoking applies those writes and goes on.
    await set_fields(stream, cadence_id, status="running")
    await stream.set_cadence_running(cadence_id, True)
    try:
        await graph.ainvoke(None, _config(cadence_id))
    finally:
        await stream.set_cadence_running(cadence_id, False)


async def resume_unfinished(stream: Stream, settings: Settings) -> None:
    """On startup: continue every cadence a crash left in `running`."""
    async with stream.sessions() as s:
        ids = (await s.scalars(select(Cadence.id).where(Cadence.status == "running"))).all()
    async def one(cid: int) -> None:
        log.info("resuming cadence %s", cid)
        try:
            await resume(stream, settings, cid)
        except Exception:
            log.exception("could not resume cadence %s", cid)

    # Each cadence has its own checkpoint thread, so they resume side by side.
    await asyncio.gather(*(one(cid) for cid in ids))
