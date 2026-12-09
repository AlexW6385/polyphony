"""Reproduce the numbers in docs/MEASUREMENTS.md.

    python scripts/bench.py ordering [--runs 3]          # no model calls
    python scripts/bench.py crash [--trials 50] [--rev REV]   # no model calls
    python scripts/bench.py cost [--repeat 3] [--only NAME ...]   # real models, costs money
    python scripts/bench.py evals-ab REV_A REV_B         # real models, costs money

`ordering` and `crash` need PostgreSQL and Redis (BENCH_DATABASE_URL,
BENCH_REDIS_URL; defaults below). `--rev` runs the crash benchmark against an
older commit (in a temporary git worktree) to get the "before" numbers.
`cost` and `evals-ab` use the models and keys in .env.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DB = os.environ.get("BENCH_DATABASE_URL",
                    "postgresql+asyncpg://postgres@localhost:5432/polyphony_test")
REDIS = os.environ.get("BENCH_REDIS_URL", "redis://localhost:6379/13")


def ordering(args) -> None:
    from polyphony.benchmarks import ordering as o

    async def go():
        print("| append | run | appends | reads | late arrivals | readers affected | seq gaps "
              "| seconds |\n|---|---|---|---|---|---|---|---|")
        for ordered in (False, True):
            for i in range(args.runs):
                r = await o.run(DB, REDIS, ordered=ordered, seed=i, writers=args.writers,
                                per_writer=args.per_writer, readers=args.readers)
                print(f"| {'ordered' if ordered else 'unordered'} | {i + 1} | {r.appends} | "
                      f"{r.reads} | {r.late_arrivals} | {r.readers_affected}/{args.readers} | "
                      f"{r.seq_gaps} | {r.seconds:.1f} |")
        print("\nthroughput without readers (appends/s, best of 3):")
        for ordered in (False, True):
            rates = [await o.throughput(DB, REDIS, ordered=ordered) for _ in range(3)]
            print(f"- {'ordered' if ordered else 'unordered'}: {max(rates):.0f}")

    asyncio.run(go())


def _worktree(rev: str) -> Path:
    """A temporary checkout of `rev` with today's benchmark code copied in."""
    wt = Path(tempfile.mkdtemp(prefix="polyphony-rev-"))
    subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "-f", str(wt), rev], check=True,
                   stdout=subprocess.DEVNULL)
    dst = wt / "polyphony" / "benchmarks"
    dst.mkdir(exist_ok=True)
    for f in ("__init__.py", "crash.py", "ordering.py"):
        shutil.copy(ROOT / "polyphony" / "benchmarks" / f, dst / f)
    shutil.copy(Path(__file__), wt / "scripts" / "bench.py")
    return wt


def crash(args) -> None:
    if args.rev:
        wt = _worktree(args.rev)
        try:
            env = {**os.environ, "PYTHONPATH": str(wt)}
            subprocess.run([sys.executable, "scripts/bench.py", "crash", "--trials",
                            str(args.trials)], cwd=wt, env=env, check=True)
        finally:
            subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(wt)])
        return
    from polyphony.benchmarks import crash as c

    r = asyncio.run(c.run(DB, REDIS, trials=args.trials, parallel=args.parallel))
    mid = r.mid_round
    print(f"trials: {r.trials} ({r.parallel} cadence(s) each), killed mid-run: {r.killed_mid_run}")
    print(f"resumed to a correct result: {r.resumed_ok}/{r.trials}")
    print(f"duplicate result records: {r.duplicate_records}, missing votes: {r.missing_votes}")
    print(f"extra model calls per trial (avg): {r.avg_extra_calls:.2f}")
    if mid:
        print(f"killed mid-round: {len(mid)} trials, extra calls avg {sum(mid) / len(mid):.2f} "
              f"(a round is {c.VOICES} calls)")
    if r.parallel > 1:
        tdv = r.talk_during_votes
        print(f"snapshot changed: {r.snapshot_changed}; thoughts appended while votes ran: "
              f"avg {sum(tdv) / len(tdv):.1f}, min {min(tdv)}")
    if r.failures:
        print("failures:", r.failures)


def cost(args) -> None:
    from polyphony.benchmarks import cost as c

    results = asyncio.run(c.run(repeat=args.repeat, only=args.only, configs=args.configs))
    print(c.table(results))


def evals_ab(args) -> None:
    """Run the eval scenarios at two commits and compare the judge's scores."""
    outs = []
    for rev in (args.rev_a, args.rev_b):
        wt = _worktree(rev)
        try:
            before = set((wt / "evals" / "results").glob("*.json")) \
                if (wt / "evals" / "results").exists() else set()
            subprocess.run([sys.executable, "scripts/eval.py"], cwd=wt, check=True,
                           env={**os.environ, "PYTHONPATH": str(wt)})
            new = sorted(set((wt / "evals" / "results").glob("*.json")) - before)[-1]
            keep = ROOT / "evals" / "results" / f"ab-{rev[:10]}-{new.name}"
            keep.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(new, keep)
            outs.append(keep)
        finally:
            subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(wt)])
    from polyphony.evals.runner import compare

    print(compare(str(outs[0]), str(outs[1])))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ordering")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--writers", type=int, default=11)
    p.add_argument("--per-writer", type=int, default=60)
    p.add_argument("--readers", type=int, default=11)
    p.set_defaults(fn=ordering)
    p = sub.add_parser("crash")
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--rev", help="run against an older commit for the 'before' numbers")
    p.add_argument("--parallel", type=int, default=1, help="cadences per trial, run at once")
    p.set_defaults(fn=crash)
    p = sub.add_parser("cost")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--only", nargs="*")
    p.add_argument("--configs", nargs="*")
    p.set_defaults(fn=cost)
    p = sub.add_parser("evals-ab")
    p.add_argument("rev_a")
    p.add_argument("rev_b")
    p.set_defaults(fn=evals_ab)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
