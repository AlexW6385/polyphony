# Measurements

Every number here comes from a script in this repo and can be rerun. `ordering` and `crash`
need only PostgreSQL and Redis; `cost` and `evals-ab` call real models and cost money.

```bash
python scripts/bench.py ordering             # ordering under concurrent appends
python scripts/bench.py crash --trials 50    # kill -9 during a vote, then resume
python scripts/bench.py crash --trials 50 --rev <old-commit>   # the same, on older code
python scripts/bench.py crash --trials 50 --parallel 4         # four votes at once, talk going on
python scripts/bench.py cost --repeat 3      # listen gate and prompt caching, real models
python scripts/bench.py evals-ab <rev-a> <rev-b>   # judge scores before/after a prompt change
```

Defaults: `BENCH_DATABASE_URL=postgresql+asyncpg://postgres@localhost:5432/polyphony_test`,
`BENCH_REDIS_URL=redis://localhost:6379/13`. The tests in `tests/test_recovery.py` cover the
same properties in a few seconds (`pytest tests/test_recovery.py`).

## 1. Ordering under concurrent appends

11 writers (one per voice) append 60 thoughts each while 11 readers poll the recent window,
as listening voices do. A *late arrival* is a thought a reader sees only after it has already
seen a later one: it acted on a window that was missing it.

The original append let PostgreSQL's sequence assign `seq`, but nothing ordered the commits:
seq 6 could commit and reach Redis before seq 5. Appends now take a session-level advisory lock
around assign-seq, commit and the Redis push, so commit order equals seq order equals visibility
order.

| append | late arrivals (3 runs) | readers affected | seq gaps |
|---|---|---|---|
| original (sequence only) | 58, 92, 98 | 11/11 every run | 0 |
| ordered (advisory lock) | 0, 0, 0 | 0/11 | 0 |

Cost of serializing appends, 11 writers and no readers: 472 → 404 appends/s. A live room
appends a few thoughts per second at most.

## 2. Crash recovery of a vote (cadence)

Each trial starts a vote among 11 voices in a child process with the PostgreSQL checkpointer
and a scripted model (20–80 ms per answer), kills the child with SIGKILL at a random moment,
then resumes as a restarted server does. Correct = resolved, all 11 votes, exactly one result
thought. A vote needs 22 model calls (11 per round); calls above that are redone work.

Changes: each voice's answer in a round is now its own LangGraph task (so it is checkpointed
when it arrives, not when the whole round finishes); the result thought is appended before the
cadence is marked resolved, and appending checks for an existing result first; a vote that
crashed before its first checkpoint is restarted from its stored question.

| code | resumed correctly (50 kills) | failures | extra calls when killed mid-round |
|---|---|---|---|
| original (7b23116) | 47/50 | 1 result lost (marked resolved before the result was written), 2 stuck "running" forever (killed before the first checkpoint) | 6.75 avg (4 trials) |
| current | 50/50 | none | 0.07 avg (14 trials) |

The same three failure modes are pinned by deterministic tests in `tests/test_recovery.py`;
all four crash tests fail on the original code and pass now.

## 3. Crash recovery with several votes open at once

Votes no longer stop the discussion, and the secretary can keep up to three open at once. Each
trial now starts four votes side by side in the child process while a scripted discussion keeps
appending to the stream, kills the child with SIGKILL at a random moment, and resumes. A trial is
correct only if all four votes resolve with all 11 votes and one result each, and each vote still
reads the stream as of the thought it was called at (its `as_of_seq`) even though the stream grew
meanwhile.

This found a bug the single-vote benchmark almost never hits. When every voice of a round had
saved its answer (LangGraph pending writes) but the process died before the round's checkpoint
was written, the saved state had no `next` step and the resume code took the vote for finished:
it stayed "running" with no result, forever. With four votes sharing the checkpointer that window
is wide. The fix: a vote is finished only when the state has neither a `next` step nor pending
tasks; otherwise invoking applies the saved answers and goes on.

| code | trials with all 4 votes resumed correctly (50 kills) | votes stuck | snapshot changed |
|---|---|---|---|
| before the fix | 29/50 | 31 of 200 | 0 |
| current | 50/50 | 0 of 200 | 0 |

The single-vote benchmark on the current code: 50/50, 0.12 extra calls per trial. The failure
mode is pinned by `test_crash_after_a_round_answered_but_before_its_checkpoint`, which fails on
the old check and passes now.

## 4. Cost: listen gate and prompt caching (needs API keys)

From the `/stats` page of real use (November 2026, real model calls): 744 listens, 16% of
which decided to speak and went on to the speak model.

`scripts/bench.py cost` runs the eval scenarios under three configurations and reads every
model call from `llm_calls`: the design (cheap listen model, caching on), caching off, and the
speak model doing every listen. It reports calls, escalation rate (listens that led to a full
reply), input tokens, the share read from cache, listen latency and, with prices filled in
`polyphony/benchmarks/prices.yaml`, cost. Not run yet.

## 5. Eval scores before/after a prompt change (needs API keys)

`scripts/bench.py evals-ab A B` runs every scenario at two commits and compares the judge's
1–5 scores (outcome, repetition, voice fidelity, engagement, convergence). For the
anti-repetition prompt change: `evals-ab 7b23116~1 7b23116` (fetch enough history first:
`git fetch --depth=50 origin master`). Not run yet.
