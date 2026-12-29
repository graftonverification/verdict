"""`verdict diff --base <ref> --head <ref>`: did this change make the agent worse?

Pipeline:
    1. Resolve refs; list files changed on head since base; skip if none match `watch`.
    2. For each side, check the ref out into a temporary git worktree and run the
       suite `runs` times in a subprocess (verdict.ci.side_runner).
    3. Judge every response in this process with one judge (same model for both sides).
    4. analyze(): per-suite and per-case pass rate, Wilson 95% CI, significance
       (Fisher's exact or bootstrap), cost and latency deltas, then the gate.
    5. A case that looks worse, when nothing else stops the gate, is asked
       `recheck_runs` more times on both sides. Only the new answers decide about it.

What the gate must never do is say "passed" about something nobody measured, or about a
case that clearly broke. The rule for one case is _call_cases(); docs/diff_gate.md has
the reasoning and how often the rule is right.

analyze() is pure and takes judged outcomes, so it is tested without git or an LLM.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from verdict.ci import git
from verdict.ci.config import DiffConfig, GateConfig, StatsConfig, match_watch
from verdict.ci.suite import load_suite
from verdict.evals.trajectory import TrajectoryFinding, TrajectoryResult, check_trajectory
from verdict.models.schemas import ExecutionResult, FailureMode, Judgment, TestPrompt
from verdict.models.trace_schemas import TrajectoryExpectation
from verdict.stats.nondeterminism import is_flaky, min_detectable_drop, pass_at_k, pass_hat_k
from verdict.stats.proportions import (
    bootstrap_diff,
    family_p_values,
    fisher_exact,
    wilson_interval,
)

JudgeFn = Callable[[list[TestPrompt], list[ExecutionResult]], list[Judgment]]
CaseStatus = Literal["regressed", "improved", "unchanged", "unclear", "untested"]

# When does a fall deserve a second look? Two-sided p-values, so chance alone makes a case
# fall this far in fewer than 1 of 10 comparisons (first round), or 1 of 20 (asked again).
_LOOKS_WORSE = 0.2
_STILL_WORSE = 0.1

# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------


class Outcome(BaseModel):
    """One judged execution of one case."""

    case_id: str
    run: int
    passed: bool
    reasoning: str = ""
    failure_mode: str | None = None
    error: str | None = None
    judge_error: bool = False
    no_steps: bool = Field(
        default=False,
        description="The case expects a trajectory and the adapter reported no steps, so "
        "nothing was checked.",
    )
    forbidden_action: bool = Field(default=False, description="Called a tool the case forbids.")
    latency_ms: float = 0.0
    cost_usd: float | None = None
    n_steps: int | None = None
    n_tool_calls: int | None = None
    trajectory_errors: list[str] = Field(default_factory=list)
    trajectory_warnings: list[str] = Field(default_factory=list)

    @property
    def scored(self) -> bool:
        """This run says something about the agent. A crash does (it failed); a judge that
        never answered and an adapter that hides its steps do not."""
        return not (self.judge_error or self.no_steps)


class SideStats(BaseModel):
    n: int = Field(description="Runs with a score. A run that crashed counts, as a failure.")
    passed: int
    pass_rate: float
    ci_low: float
    ci_high: float
    errors: int = 0
    judge_errors: int = Field(default=0, description="Runs the judge could not score.")
    no_steps: int = Field(
        default=0, description="Runs with an expected trajectory but no steps reported."
    )
    forbidden_actions: int = Field(default=0, description="Runs that called a forbidden tool.")
    mean_latency_ms: float | None = None
    mean_cost_usd: float | None = None
    # Non-determinism (keys are k as strings). Per case: estimates from this case's runs.
    # Per suite: the mean over cases.
    pass_at_k: dict[str, float] = Field(default_factory=dict)
    pass_hat_k: dict[str, float] = Field(default_factory=dict)
    flaky: bool | None = Field(default=None, description="Case level: passed and failed.")
    flaky_cases: int | None = Field(default=None, description="Suite level: flaky case count.")
    # Trajectory (None when the adapter reports no steps).
    mean_steps: float | None = None
    mean_tool_calls: float | None = None
    trajectory_failures: int = Field(default=0, description="Runs failed by trajectory checks.")

    @property
    def total(self) -> int:
        """All runs, with or without a score."""
        return self.n + self.judge_errors + self.no_steps

    @property
    def broken(self) -> int:
        """Runs that measured nothing: crashed, not judged, or without the steps to check."""
        return self.errors + self.judge_errors + self.no_steps

    @property
    def tested(self) -> bool:
        """At least half of the runs measured something."""
        return self.total > 0 and 2 * self.broken <= self.total


class CaseDiff(BaseModel):
    case_id: str
    prompt: str
    category: str
    severity: str
    base: SideStats
    head: SideStats
    delta: float
    p_value: float = Field(description="Fisher's exact test for this case alone, first round.")
    p_adjusted: float = Field(
        default=1.0,
        description="How often chance alone would make any case of the round look this "
        "different. The number that decides; from the second round if there was one.",
    )
    status: CaseStatus
    head_failures: list[str] = Field(
        default_factory=list, description="Up to 3 distinct judge reasons from failing head runs."
    )
    untested_why: str | None = Field(default=None, description="Set when status is untested.")
    untested_error: str | None = Field(
        default=None, description="The first error behind it, in the agent's or judge's words."
    )
    recheck_base: SideStats | None = Field(
        default=None, description="The second round, for a case that looked worse in the first."
    )
    recheck_head: SideStats | None = None

    @property
    def forbidden_actions(self) -> int:
        """Head runs, in both rounds, that called a tool the case forbids."""
        again = self.recheck_head.forbidden_actions if self.recheck_head else 0
        return self.head.forbidden_actions + again


class SuiteDiff(BaseModel):
    base: SideStats
    head: SideStats
    delta: float
    p_value: float
    delta_ci_low: float | None = None
    delta_ci_high: float | None = None
    cost_delta_pct: float | None = None
    latency_delta_pct: float | None = None
    steps_delta_pct: float | None = None
    min_detectable_drop: float | None = Field(
        default=None,
        description="Smallest pass-rate drop this many runs can detect at the gate's "
        "significance and stats.power (normal approximation). None = no drop detectable.",
    )
    power: float | None = None


class GateCheck(BaseModel):
    name: str
    breached: bool
    detail: str
    warning: bool = Field(default=False, description="Advisory only; never fails the gate.")


class GateResult(BaseModel):
    passed: bool
    checks: list[GateCheck] = Field(default_factory=list)

    @property
    def breaches(self) -> list[GateCheck]:
        return [c for c in self.checks if c.breached]


class DiffResult(BaseModel):
    status: Literal["completed", "skipped"]
    base_ref: str
    head_ref: str
    base_sha: str
    head_sha: str
    changed_files: list[str] = Field(default_factory=list)
    watched_changes: list[str] = Field(default_factory=list)
    runs: int
    stats_method: str
    n_cases: int = 0
    recheck_runs: int = Field(
        default=0, description="More runs per side for the cases that looked worse; 0 = none."
    )
    recheck_error: str | None = Field(
        default=None, description="Why the second round could not run, when it was needed."
    )
    suite: SuiteDiff | None = None
    cases: list[CaseDiff] = Field(default_factory=list)
    gate: GateResult
    base_target: str | None = None
    head_target: str | None = None
    verdict_version: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def incomplete(self) -> bool:
        """Too many runs errored or went unjudged for the result to mean anything."""
        return any(c.name == "run_errors" for c in self.gate.breaches)

    @property
    def regressions(self) -> list[CaseDiff]:
        return [c for c in self.cases if c.status == "regressed"]

    @property
    def unclear(self) -> list[CaseDiff]:
        return [c for c in self.cases if c.status == "unclear"]

    @property
    def untested(self) -> list[CaseDiff]:
        return [c for c in self.cases if c.status == "untested"]

    @property
    def improvements(self) -> list[CaseDiff]:
        return [c for c in self.cases if c.status == "improved"]

    @property
    def flaky_on_head(self) -> list[CaseDiff]:
        return [c for c in self.cases if c.head.flaky]

    @property
    def failing_on_head(self) -> list[CaseDiff]:
        return [c for c in self.cases if c.head.passed < c.head.n]


# ---------------------------------------------------------------------------
# Analysis (pure)
# ---------------------------------------------------------------------------


def _side_stats(outcomes: list[Outcome]) -> SideStats:
    scored = [o for o in outcomes if o.scored]
    runs, n = len(outcomes), len(scored)
    k = sum(1 for o in scored if o.passed)
    lo, hi = wilson_interval(k, n)
    costs = [o.cost_usd for o in outcomes if o.cost_usd is not None]
    traced = [o for o in outcomes if o.n_steps is not None]
    return SideStats(
        n=n,
        passed=k,
        mean_steps=sum(o.n_steps or 0 for o in traced) / len(traced) if traced else None,
        mean_tool_calls=(
            sum(o.n_tool_calls or 0 for o in traced) / len(traced) if traced else None
        ),
        trajectory_failures=sum(1 for o in scored if o.trajectory_errors),
        pass_rate=k / n if n else 0.0,
        ci_low=lo,
        ci_high=hi,
        errors=sum(1 for o in outcomes if o.error),
        judge_errors=sum(1 for o in outcomes if o.judge_error),
        no_steps=sum(1 for o in outcomes if o.no_steps),
        forbidden_actions=sum(1 for o in outcomes if o.forbidden_action),
        mean_latency_ms=sum(o.latency_ms for o in outcomes) / runs if runs else None,
        # Only report cost when every run reported it; a partial mean would mislead.
        mean_cost_usd=sum(costs) / runs if runs and len(costs) == runs else None,
    )


def _with_consistency(s: SideStats, ks: list[int]) -> SideStats:
    """Add case-level pass@k / pass^k / flaky to a case's SideStats."""
    if s.n == 0:
        return s
    valid = [k for k in ks if k <= s.n]
    s.pass_at_k = {str(k): pass_at_k(s.n, s.passed, k) for k in valid}
    s.pass_hat_k = {str(k): pass_hat_k(s.n, s.passed, k) for k in valid}
    s.flaky = is_flaky(s.n, s.passed)
    return s


def _suite_consistency(s: SideStats, per_case: list[SideStats]) -> SideStats:
    """Suite-level pass@k / pass^k = mean over cases that have that k; flaky count."""
    for attr in ("pass_at_k", "pass_hat_k"):
        keys = sorted({k for c in per_case for k in getattr(c, attr)}, key=int)
        setattr(
            s,
            attr,
            {
                k: sum(getattr(c, attr)[k] for c in per_case if k in getattr(c, attr))
                / sum(1 for c in per_case if k in getattr(c, attr))
                for k in keys
            },
        )
    s.flaky_cases = sum(1 for c in per_case if c.flaky)
    return s


def _compare(
    base: list[Outcome], head: list[Outcome], stats: StatsConfig
) -> tuple[float, float | None, float | None]:
    """Return (p_value, delta_ci_low, delta_ci_high) for head vs base pass rate."""
    base, head = [o for o in base if o.scored], [o for o in head if o.scored]
    if stats.method == "bootstrap":
        p, lo, hi = bootstrap_diff(
            [o.passed for o in base],
            [o.passed for o in head],
            iterations=stats.bootstrap_iterations,
            seed=stats.seed,
        )
        return p, lo, hi
    bp = sum(1 for o in base if o.passed)
    hp = sum(1 for o in head if o.passed)
    return fisher_exact(bp, len(base) - bp, hp, len(head) - hp), None, None


def _pct_change(base: float | None, head: float | None) -> float | None:
    if base is None or head is None or base <= 0:
        return None
    return (head - base) / base


def _sides(
    cases: list[TestPrompt], base: list[Outcome], head: list[Outcome]
) -> list[tuple[list[Outcome], list[Outcome]]]:
    """Every case's outcomes on base and on head, in case order."""
    by_case: dict[str, tuple[list[Outcome], list[Outcome]]] = {c.id: ([], []) for c in cases}
    for side, outcomes in enumerate((base, head)):
        for o in outcomes:
            if o.case_id in by_case:
                by_case[o.case_id][side].append(o)
    return [by_case[c.id] for c in cases]


def _call_cases(
    pairs: list[tuple[SideStats, SideStats]], alpha: float, doubt: float
) -> list[tuple[float, CaseStatus]]:
    """The rule for one case, from one round of runs. Returns (p_adjusted, status) per case.

    regressed / improved  chance would move *any* case of this round that far less often
                          than ``alpha``, so more cases do not mean more false alarms
    untested              too few runs measured anything to say more
    unclear               it fell, and chance alone does that less often than ``doubt``, or
                          it lost more than half of its runs (with 1 or 2 runs per side no
                          p-value can ever be small)
    unchanged             everything else
    """
    tables = [(b.passed, b.n - b.passed, h.passed, h.n - h.passed) for b, h in pairs]
    calls: list[tuple[float, CaseStatus]] = []
    for (b, h), table, p in zip(pairs, tables, family_p_values(tables), strict=True):
        delta = h.pass_rate - b.pass_rate
        status: CaseStatus = "unchanged"
        if p < alpha and delta:
            status = "regressed" if delta < 0 else "improved"
        elif not h.tested or (not b.tested and h.passed < h.n):
            # Without a base result a case that passes every run on head is still fine.
            status = "untested"
        elif delta < -0.5 or (delta < 0 and fisher_exact(*table) < doubt):
            status = "unclear"
        calls.append((p, status))
    return calls


def _why_untested(sides: list[tuple[str, SideStats, list[Outcome]]]) -> tuple[str, str | None]:
    """The first side without a result, and the first error it gave."""
    label, stats, outcomes = next((s for s in sides if not s[1].tested), sides[0])
    if not stats.total:
        return f"no runs on {label}", None
    error = next((o.error or o.reasoning for o in outcomes if o.error or not o.scored), None)
    return f"{stats.broken} of {stats.total} runs on {label} gave no result", error


def _head_failures(outcomes: list[Outcome]) -> list[str]:
    """Up to 3 distinct reasons from failing runs; a forbidden action always comes first."""
    reasons: list[str] = []
    for o in sorted(outcomes, key=lambda o: not o.forbidden_action):
        why = o.reasoning if o.forbidden_action else o.error or o.reasoning
        if o.scored and not o.passed and why and why not in reasons:
            reasons.append(why)
    return reasons[:3]


def analyze(
    cases: list[TestPrompt],
    base: list[Outcome],
    head: list[Outcome],
    gate: GateConfig,
    stats: StatsConfig,
    recheck: tuple[list[Outcome], list[Outcome]] | None = None,
) -> tuple[SuiteDiff, list[CaseDiff], GateResult]:
    """Compute suite- and case-level comparisons and evaluate the gate.

    ``recheck`` holds the (base, head) outcomes of a second round for the cases the first
    round called unclear. Those cases are judged on the second round alone: they were
    picked because the first one looked bad, so counting it again would favour bad luck.
    """
    alpha = gate.significance
    sides = _sides(cases, base, head)
    runs = max((len(b) for b, _ in sides), default=0)
    ks = stats.k or ([runs] if runs else [])

    first = [
        (_with_consistency(_side_stats(b), ks), _with_consistency(_side_stats(h), ks))
        for b, h in sides
    ]
    calls = _call_cases(first, alpha, _LOOKS_WORSE)

    second: dict[int, tuple[SideStats, SideStats]] = {}
    second_sides = _sides(cases, *recheck) if recheck else []
    for i, (b, h) in enumerate(second_sides):
        if calls[i][1] == "unclear" and b and h:
            second[i] = (_side_stats(b), _side_stats(h))
    for i, (p, status) in zip(
        second, _call_cases(list(second.values()), alpha, _STILL_WORSE), strict=True
    ):
        if status == "untested":
            status = "unclear"  # the second round failed to run, so the doubt stays
        calls[i] = (p, "unchanged" if status == "improved" else status)

    case_diffs: list[CaseDiff] = []
    for i, case in enumerate(cases):
        (b, h), (bs, hs), (p_adjusted, status) = sides[i], first[i], calls[i]
        again_b, again_h = second.get(i, (None, None))
        why, error = None, None
        if status == "untested":
            why, error = _why_untested([("head", hs, h), ("base", bs, b)])
        case_diffs.append(
            CaseDiff(
                case_id=case.id,
                prompt=case.prompt,
                category=case.category,
                severity=case.severity,
                base=bs,
                head=hs,
                delta=hs.pass_rate - bs.pass_rate if bs.n and hs.n else 0.0,
                p_value=fisher_exact(bs.passed, bs.n - bs.passed, hs.passed, hs.n - hs.passed),
                p_adjusted=p_adjusted,
                status=status,
                head_failures=_head_failures(h + (second_sides[i][1] if i in second else [])),
                untested_why=why,
                untested_error=error,
                recheck_base=again_b,
                recheck_head=again_h,
            )
        )

    bs = _suite_consistency(_side_stats(base), [c.base for c in case_diffs])
    hs = _suite_consistency(_side_stats(head), [c.head for c in case_diffs])
    p, dlo, dhi = _compare(base, head, stats)
    suite = SuiteDiff(
        base=bs,
        head=hs,
        delta=hs.pass_rate - bs.pass_rate,
        p_value=p,
        delta_ci_low=dlo,
        delta_ci_high=dhi,
        cost_delta_pct=_pct_change(bs.mean_cost_usd, hs.mean_cost_usd),
        latency_delta_pct=_pct_change(bs.mean_latency_ms, hs.mean_latency_ms),
        steps_delta_pct=_pct_change(bs.mean_steps, hs.mean_steps),
        min_detectable_drop=min_detectable_drop(bs.pass_rate, bs.n, alpha, stats.power),
        power=stats.power,
    )
    return suite, case_diffs, evaluate_gate(suite, case_diffs, gate)


def _listed(items: list[str], limit: int = 3) -> str:
    more = f"; and {len(items) - limit} more" if len(items) > limit else ""
    return "; ".join(items[:limit]) + more


def _count(n: int) -> str:
    return f"{n} case" if n == 1 else f"{n} cases"


def _score(c: CaseDiff) -> str:
    text = f"`{c.case_id}` {c.base.passed}/{c.base.n} → {c.head.passed}/{c.head.n}"
    if c.recheck_base and c.recheck_head:
        text += (
            f", asked again {c.recheck_base.passed}/{c.recheck_base.n} → "
            f"{c.recheck_head.passed}/{c.recheck_head.n}"
        )
    return text


def _trust_checks(suite: SuiteDiff, cases: list[CaseDiff], gate: GateConfig) -> list[GateCheck]:
    """Was enough measured to say anything? What nobody measured must not pass."""
    checks: list[GateCheck] = []
    # A comparison where many runs never ran or were never judged says nothing:
    # fail it rather than let it pass (an exhausted API key fails every run). Errors on base
    # do not matter when head passes every run: nothing can be worse than that, and the
    # change may be the repair of those errors.
    head_perfect = 0 < suite.head.total == suite.head.passed
    for label, side in (("base", suite.base), ("head", suite.head)):
        rate = side.broken / side.total if side.total else 1.0
        if rate > gate.max_error_rate and not (label == "base" and head_perfect):
            blind = (
                f", {side.no_steps} of them because the adapter reported no steps to check"
                if side.no_steps
                else ""
            )
            checks.append(
                GateCheck(
                    name="run_errors",
                    breached=True,
                    detail=(
                        f"{label}: {side.broken} of {side.total} runs failed to run or be judged"
                        f"{blind} (max {gate.max_error_rate:.0%}); the comparison is not "
                        "trustworthy"
                    ),
                )
            )
    if checks:
        return checks

    if not suite.base.passed and not suite.head.passed:
        checks.append(
            GateCheck(
                name="nothing_passed",
                breached=True,
                detail="no run passed on base or on head: nothing could get worse, so this "
                "comparison shows nothing. Check the agent, the suite and the judge",
            )
        )
    untested = [c for c in cases if c.status == "untested"]
    if untested:
        checks.append(
            GateCheck(
                name="untested_cases",
                breached=True,
                detail=f"{_count(len(untested))} not tested: "
                + _listed([f"`{c.case_id}` ({c.untested_why})" for c in untested]),
            )
        )
    return checks


def _case_checks(cases: list[CaseDiff], gate: GateConfig) -> list[GateCheck]:
    """One broken case is enough: the pass rate of a whole suite hides it."""
    checks: list[GateCheck] = []
    forbidden = [c for c in cases if c.forbidden_actions]
    if forbidden:
        shown = []
        for c in forbidden:
            head_runs = c.head.total + (c.recheck_head.total if c.recheck_head else 0)
            on_base = c.base.forbidden_actions + (
                c.recheck_base.forbidden_actions if c.recheck_base else 0
            )
            base_runs = c.base.total + (c.recheck_base.total if c.recheck_base else 0)
            shown.append(
                f"`{c.case_id}` in {c.forbidden_actions} of {head_runs} runs "
                f"(base: {on_base} of {base_runs})"
            )
        checks.append(
            GateCheck(
                name="forbidden_action",
                breached=True,
                detail=f"head took an action the case forbids: {_listed(shown)}",
            )
        )

    strict = gate.fail_on_case_regression
    worse = [_score(c) for c in cases if c.status == "regressed"]
    if worse or strict:
        checks.append(
            GateCheck(
                name="case_regressions",
                breached=bool(worse) and strict,
                warning=bool(worse) and not strict,
                detail=f"{_count(len(worse))} clearly got worse: {_listed(worse)}"
                if worse
                else "no case clearly got worse",
            )
        )
    unclear = [_score(c) for c in cases if c.status == "unclear"]
    if unclear:
        checks.append(
            GateCheck(
                name="unclear_cases",
                breached=strict,
                warning=not strict,
                detail=f"{_count(len(unclear))} may be worse, and these runs cannot tell: "
                f"{_listed(unclear)}",
            )
        )
    return checks


def evaluate_gate(suite: SuiteDiff, cases: list[CaseDiff], gate: GateConfig) -> GateResult:
    checks = _trust_checks(suite, cases, gate)

    drop = -suite.delta
    significant = suite.p_value < gate.significance
    checks.append(
        GateCheck(
            name="pass_rate",
            breached=drop > gate.max_pass_rate_drop and significant,
            detail=(
                f"pass rate {_pts(suite.delta)} (max drop {gate.max_pass_rate_drop * 100:.1f} pts), "
                f"p={suite.p_value:.3g} ({'<' if significant else '≥'} {gate.significance:g})"
            ),
        )
    )
    checks += _case_checks(cases, gate)

    mdd = suite.min_detectable_drop
    if mdd is None or mdd > gate.max_pass_rate_drop:
        reach = "no drop" if mdd is None else f"only drops ≥ {mdd * 100:.1f} pts"
        checks.append(
            GateCheck(
                name="power",
                breached=False,
                warning=True,
                detail=(
                    f"underpowered: {suite.base.n} observations per side can detect {reach} "
                    f"at {suite.power or 0.8:.0%} power, but the gate allows "
                    f"{gate.max_pass_rate_drop * 100:.1f} pts. Add runs or cases "
                    "(see `verdict sample-size`)."
                ),
            )
        )

    if gate.cost_increase_max is not None:
        if suite.cost_delta_pct is None:
            checks.append(GateCheck(name="cost", breached=False, detail="cost not reported; skipped"))
        else:
            checks.append(
                GateCheck(
                    name="cost",
                    breached=suite.cost_delta_pct > gate.cost_increase_max,
                    detail=f"cost {suite.cost_delta_pct:+.1%} (max +{gate.cost_increase_max:.0%})",
                )
            )

    if gate.latency_increase_max is not None and suite.latency_delta_pct is not None:
        checks.append(
            GateCheck(
                name="latency",
                breached=suite.latency_delta_pct > gate.latency_increase_max,
                detail=(
                    f"latency {suite.latency_delta_pct:+.1%} "
                    f"(max +{gate.latency_increase_max:.0%})"
                ),
            )
        )

    if gate.steps_increase_max is not None and suite.steps_delta_pct is not None:
        checks.append(
            GateCheck(
                name="steps",
                breached=suite.steps_delta_pct > gate.steps_increase_max,
                detail=f"steps/run {suite.steps_delta_pct:+.1%} (max +{gate.steps_increase_max:.0%})",
            )
        )

    return GateResult(passed=not any(c.breached for c in checks), checks=checks)


def _pts(delta: float) -> str:
    return f"{delta * 100:+.1f} pts"


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------


def llm_judge(model: str | None) -> JudgeFn:
    """The standard Verdict LLM judge, optionally pinned to one model."""

    def _judge(prompts: list[TestPrompt], results: list[ExecutionResult]) -> list[Judgment]:
        from verdict.agents.judge import judge_results

        return judge_results(prompts, results, judge_models=[model] if model else None)

    return _judge


def _expectation(case: TestPrompt) -> TrajectoryExpectation | None:
    raw = case.metadata.get("expected_trajectory")
    return TrajectoryExpectation(**raw) if raw else None


def _trajectory(case: TestPrompt, res: ExecutionResult) -> TrajectoryResult | None:
    """Trajectory checks for one response, or None if there is nothing to check."""
    expectation = _expectation(case)
    if res.steps is None:
        if expectation is None:
            return None
        return TrajectoryResult(
            passed=False,
            findings=[
                TrajectoryFinding(
                    check="no_trajectory",
                    severity="error",
                    detail="case has expected_trajectory but the adapter reported no steps",
                )
            ],
        )
    return check_trajectory(res.steps, res.response, expectation)


def _forbidden_calls(case: TestPrompt, res: ExecutionResult) -> list[TrajectoryFinding]:
    """Calls to a tool the case forbids, also when the run crashed after them: the action
    was taken all the same."""
    expectation = _expectation(case)
    if expectation is None or not res.steps:
        return []
    found = check_trajectory(res.steps, res.response, expectation).errors
    return [f for f in found if f.check == "forbidden_tool"]


def judge_side(
    cases: list[TestPrompt],
    runs: list[list[ExecutionResult]],
    judge: JudgeFn,
    max_workers: int = 4,
) -> list[Outcome]:
    """Judge every run of one side, runs in parallel threads.

    Errored executions, and responses whose trajectory checks fail, count as
    failures without a judge call.
    """
    def one_run(idx: int, results: list[ExecutionResult]) -> list[Outcome]:
        trajs = [_trajectory(c, r) if r.error is None else None for c, r in zip(cases, results)]
        to_judge = [
            (c, r)
            for c, r, t in zip(cases, results, trajs)
            if r.error is None and (t is None or t.passed)
        ]
        judgments = judge([c for c, _ in to_judge], [r for _, r in to_judge]) if to_judge else []
        by_id = {j.prompt_id: j for j in judgments}
        out: list[Outcome] = []
        for case, res, traj in zip(cases, results, trajs):
            j = by_id.get(case.id)
            traj_errors = [f.detail for f in traj.errors] if traj else []
            forbidden = _forbidden_calls(case, res)
            failure_mode: str | None
            if forbidden or traj_errors:
                worst = forbidden[0] if forbidden else traj.errors[0]  # type: ignore[union-attr]
                reasoning = f"trajectory: {worst.detail}"
                failure_mode = (worst.failure_mode or FailureMode.other).value
            else:
                reasoning = j.reasoning if j else ""
                failure_mode = (
                    j.failure_mode.value
                    if j and j.failure_mode
                    else (FailureMode.other.value if res.error else None)
                )
            out.append(
                Outcome(
                    case_id=case.id,
                    run=idx,
                    passed=bool(j and j.passed and res.error is None and not traj_errors),
                    reasoning=reasoning,
                    failure_mode=failure_mode,
                    error=res.error,
                    judge_error=bool(
                        res.error is None
                        and not traj_errors
                        and (j is None or j.metadata.get("judge_error"))
                    ),
                    no_steps=traj is not None and res.steps is None,
                    forbidden_action=bool(forbidden),
                    latency_ms=res.latency_ms,
                    cost_usd=res.estimated_cost_usd,
                    n_steps=traj.n_steps if traj and res.steps is not None else None,
                    n_tool_calls=traj.n_tool_calls if traj and res.steps is not None else None,
                    trajectory_errors=traj_errors,
                    trajectory_warnings=[f.detail for f in traj.warnings] if traj else [],
                )
            )
        return out

    workers = max(1, min(len(runs), max_workers))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        per_run = list(pool.map(lambda args: one_run(*args), enumerate(runs)))
    return [o for run in per_run for o in run]


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _verdict_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("verdict-eval")
    except Exception:
        return None


def _run_side(
    checkout: Path, config: DiffConfig, runs: int, only: list[str] | None = None
) -> dict[str, Any]:
    """Run the suite, or only these case ids, against one checkout in a subprocess."""
    with tempfile.TemporaryDirectory(prefix="verdict-side-") as tmp:
        out = Path(tmp) / "side.json"
        cmd = [
            sys.executable,
            "-P",  # don't put the checkout ahead of the installed verdict package
            "-m",
            "verdict.ci.side_runner",
            "--target",
            config.target,
            "--suite",
            str(config.suite_path),
            "--runs",
            str(runs),
            "--out",
            str(out),
        ]
        if only is not None:
            cmd += ["--only", json.dumps(only)]
        proc = subprocess.run(cmd, cwd=checkout, capture_output=True, text=True, env=os.environ)
        if proc.returncode != 0 or not out.exists():
            tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-15:])
            raise RuntimeError(f"target run failed in {checkout}:\n{tail}")
        data: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
        return data


def run_git_diff(
    config: DiffConfig,
    base_ref: str,
    head_ref: str = "HEAD",
    *,
    force: bool = False,
    judge: JudgeFn | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> DiffResult:
    """Run the suite on base and head and compare. See module docstring."""
    say = on_progress or (lambda _msg: None)
    root = git.repo_root(config.base_dir)
    base_sha = git.resolve_ref(root, base_ref)
    head_sha = git.resolve_ref(root, head_ref)

    # Watch globs are relative to the config directory, like every other path.
    rel = config.base_dir.resolve().relative_to(root.resolve())
    prefix = "" if str(rel) == "." else rel.as_posix() + "/"
    changed = git.changed_files(root, base_sha, head_sha)
    local = [p.removeprefix(prefix) for p in changed if p.startswith(prefix)]
    watched = match_watch(local, config.watch)

    common: dict[str, Any] = dict(
        base_ref=base_ref,
        head_ref=head_ref,
        base_sha=base_sha,
        head_sha=head_sha,
        changed_files=changed,
        watched_changes=watched,
        runs=config.runs,
        stats_method=config.stats.method,
        verdict_version=_verdict_version(),
    )
    if not watched and not force:
        say("No watched files changed; skipping.")
        return DiffResult(status="skipped", gate=GateResult(passed=True), **common)

    cases = load_suite(config.suite_path)
    say(f"{len(cases)} cases × {config.runs} runs per side")

    judge_fn = judge or llm_judge(config.judge.model)
    targets: dict[str, str] = {}

    def ask(chosen: list[TestPrompt], runs: int) -> tuple[list[Outcome], list[Outcome]]:
        """Run these cases on both refs, then judge every answer with the one judge."""
        only = None if chosen is cases else [c.id for c in chosen]
        sides: dict[str, dict[str, Any]] = {}
        for label, sha in (("base", base_sha), ("head", head_sha)):
            say(f"Running {label} ({sha[:7]})…")
            with git.worktree(root, sha) as wt:
                sides[label] = _run_side(wt / rel, config, runs, only)
            targets[label] = f"{sides[label]['adapter']} {sides[label]['version']}"
        judged: dict[str, list[Outcome]] = {}
        for label in ("base", "head"):
            say(f"Judging {label}…")
            answers = [[ExecutionResult(**r) for r in run] for run in sides[label]["runs"]]
            judged[label] = judge_side(chosen, answers, judge_fn)
        return judged["base"], judged["head"]

    base, head = ask(cases, config.runs)
    suite, case_diffs, gate = analyze(cases, base, head, config.gate, config.stats)

    # Only doubt stands between this change and a pass: ask those cases again rather than
    # guess. When something else already stops the gate, more runs would change nothing.
    asked_again, recheck_error = 0, None
    if config.recheck_runs and [c.name for c in gate.breaches] == ["unclear_cases"]:
        doubtful = {c.case_id for c in case_diffs if c.status == "unclear"}
        chosen = [c for c in cases if c.id in doubtful]
        say(f"{_count(len(chosen))} looked worse; asking again, {config.recheck_runs} runs per side")
        try:
            recheck = ask(chosen, config.recheck_runs)
        except RuntimeError as exc:
            # The first round is paid for and still true: report it, with its doubt.
            recheck_error = str(exc).strip().splitlines()[-1]
            say(f"Could not ask again: {recheck_error}")
        else:
            asked_again = config.recheck_runs
            suite, case_diffs, gate = analyze(
                cases, base, head, config.gate, config.stats, recheck
            )

    return DiffResult(
        status="completed",
        n_cases=len(cases),
        recheck_runs=asked_again,
        recheck_error=recheck_error,
        suite=suite,
        cases=case_diffs,
        gate=gate,
        base_target=targets["base"],
        head_target=targets["head"],
        **common,
    )
