"""How often is the gate of `verdict diff` right? Measures it on simulated agents.

    python scripts/gate_error_rates.py                     # about a minute
    python scripts/gate_error_rates.py --comparisons 1000  # the table in docs/diff_gate.md

Runs the real decision (`analyze`, with its second round) on runs drawn at random, so it
needs no model, no judge and no network. Every case of a suite passes equally often. That
is the hard situation for false alarms: every case is shaky, not just a few.

Three changes are simulated: nothing changed; one case now always fails; one case now
passes half as often as before. The rest of the suite stays the same.
"""

from __future__ import annotations

import argparse
import random
from multiprocessing import Pool

from verdict.ci.config import DiffConfig, GateConfig, StatsConfig
from verdict.ci.diff import Outcome, analyze
from verdict.models.schemas import TestPrompt

SIZES = (10, 30, 60)
RUNS = (5, 10)
RIGHT = (0.80, 0.90, 0.95, 0.99)
CHANGES = {"nothing": 1.0, "always fails": 0.0, "half": 0.5}  # factor on one case
AGAIN: int = DiffConfig.model_fields["recheck_runs"].default


def simulate(job: tuple[int, int, float, str, int]) -> dict[str, float]:
    """Compare `n` pairs of suites. The share stopped, the share that the whole suite's
    pass rate alone would have stopped (the rule before cases counted), and the extra runs."""
    size, runs, right, change, n = job
    rng = random.Random(repr(job))  # its own seed: the result does not depend on the order
    cases = [
        TestPrompt(id=f"c{i}", prompt="p", expected_behavior="e", category="correctness",
                   severity="medium")
        for i in range(size)
    ]
    outcomes = {
        (c.id, run, passed): Outcome(case_id=c.id, run=run, passed=passed)
        for c in cases for run in range(max(runs, AGAIN)) for passed in (True, False)
    }

    def side(chosen: list[TestPrompt], times: int, factor: float) -> list[Outcome]:
        return [
            outcomes[c.id, run, rng.random() < right * (factor if c.id == "c0" else 1.0)]
            for c in chosen for run in range(times)
        ]

    gate, stats = GateConfig(), StatsConfig()
    total = dict.fromkeys(("stopped", "whole suite", "extra runs"), 0.0)
    for _ in range(n):
        base, head = side(cases, runs, 1.0), side(cases, runs, CHANGES[change])
        _, diffs, result = analyze(cases, base, head, gate, stats)
        reasons = [c.name for c in result.breaches]
        total["whole suite"] += "pass_rate" in reasons
        if reasons == ["unclear_cases"]:
            doubtful = [c for c, d in zip(cases, diffs, strict=True) if d.status == "unclear"]
            again = (side(doubtful, AGAIN, 1.0), side(doubtful, AGAIN, CHANGES[change]))
            _, _, result = analyze(cases, base, head, gate, stats, again)
            reasons = [c.name for c in result.breaches]
            total["extra runs"] += len(doubtful) * AGAIN / (size * runs)
        total["stopped"] += bool(reasons)
    return {k: v / n for k, v in total.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--comparisons", type=int, default=300, help="per number in the table")
    parser.add_argument("--processes", type=int, default=3)
    args = parser.parse_args()

    settings = [(size, runs, right) for size in SIZES for runs in RUNS for right in RIGHT]
    jobs = [(*s, change, args.comparisons) for s in settings for change in CHANGES]
    with Pool(args.processes) as pool:
        # The largest suites take longest: start them first.
        results = dict(zip(reversed(jobs), pool.map(simulate, reversed(jobs), 1), strict=True))

    print(f"{args.comparisons} comparisons per number, {AGAIN} runs when a case is asked again\n")
    print("| Cases | Runs per side | Runs that pass | Nothing changed: stopped by mistake (before) "
          "| Extra runs | One case now always fails: stopped (before) "
          "| One case half as good: stopped |")
    print("|" + "---|" * 7)
    for size, runs, right in settings:
        same, broken, half = (
            results[size, runs, right, c, args.comparisons] for c in CHANGES
        )
        print(f"| {size} | {runs} | {right:.0%} "
              f"| {same['stopped']:.1%} ({same['whole suite']:.1%}) | +{same['extra runs']:.0%} "
              f"| {broken['stopped']:.0%} ({broken['whole suite']:.0%}) "
              f"| {half['stopped']:.0%} |")


if __name__ == "__main__":
    main()
