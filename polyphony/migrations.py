"""Ordered, idempotent SQL steps, run by `init_db` after `create_all`.

`create_all` creates tables that do not exist yet; it never alters existing
ones. Every change to an existing table (or anything `create_all` cannot
express) is a step here. Each step must be safe to run again.

"""

from __future__ import annotations

import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

log = logging.getLogger(__name__)

STEPS: list[tuple[str, str]] = [
    ("conscious kind",
     "UPDATE thoughts SET kind = 'conscious' WHERE kind IN ('person', 'theme')"),
    ("conscious author", "UPDATE thoughts SET author = 'conscious' WHERE author = 'person'"),
    ("senses.feeds",
     "ALTER TABLE senses ADD COLUMN IF NOT EXISTS feeds JSONB NOT NULL DEFAULT '[]'"),
    ("llm_calls.queue_ms", "ALTER TABLE llm_calls DROP COLUMN IF EXISTS queue_ms"),
    ("drop listen_samples (no local listen)", "DROP TABLE IF EXISTS listen_samples"),
    ("senses.daily_at",
     "ALTER TABLE senses ADD COLUMN IF NOT EXISTS daily_at VARCHAR(5) NOT NULL DEFAULT '04:00'"),
    ("senses.every_minutes", "ALTER TABLE senses DROP COLUMN IF EXISTS every_minutes"),
    ("cadences.options",
     "ALTER TABLE cadences ADD COLUMN IF NOT EXISTS options JSONB NOT NULL DEFAULT '[]'"),
    ("drop keys (now frames, reseeded from mind/frame.md)", "DROP TABLE IF EXISTS keys"),
    ("drop senses.search (voices search when they speak)",
     "ALTER TABLE senses DROP COLUMN IF EXISTS search"),
    ("cadences.as_of_seq", "ALTER TABLE cadences ADD COLUMN IF NOT EXISTS as_of_seq BIGINT"),
    ("listens.want_vote",
     "ALTER TABLE listens ADD COLUMN IF NOT EXISTS want_vote BOOLEAN NOT NULL DEFAULT false"),
    ("listens.ask", "ALTER TABLE listens ADD COLUMN IF NOT EXISTS ask TEXT NOT NULL DEFAULT ''"),
    ("the conscious part is now the convener (kind)",
     "UPDATE thoughts SET kind = 'convener' WHERE kind = 'conscious'"),
    ("the conscious part is now the convener (author)",
     "UPDATE thoughts SET author = 'convener' WHERE author = 'conscious'"),
    ("the clerk is now the secretary (cadences)",
     "UPDATE cadences SET proposed_by = 'secretary' WHERE proposed_by = 'clerk'"),
    ("the clerk is now the secretary (llm_calls)",
     "UPDATE llm_calls SET purpose = 'secretary' WHERE purpose = 'clerk'"),
]


async def run_migrations(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        for name, sql in STEPS:
            await conn.execute(text(sql))
