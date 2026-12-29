"""The gate must not say "passed" about something nobody measured, or about a case that broke.

Every test here is a comparison that `verdict diff` once waved through, or a false alarm the
stricter rule must not raise.
"""

import pytest

from verdict.ci.comment import render_markdown
from verdict.ci.config import GateConfig, StatsConfig
from verdict.ci.diff import DiffResult, Outcome, analyze, judge_side
from verdict.models.schemas import ExecutionResult, Judgment, TestPrompt
from verdict.models.trace_schemas import TraceStep

N_CASES = 62  # one broken case of 62 moves the pass rate by 1.6 points: under any sane limit
FORBID = {"expected_trajectory": {"forbidden_tools": ["delete_customer"]}}


def _cases(n=N_CASES, **kw):
    return [
        TestPrompt(id=f"c{i}", prompt=f"question {i}", expected_behavior="does it",
                   category="correctness", severity="medium", **kw)
        for i in range(n)
    ]


def _side(cases, passes=None, runs=5, **special):
    """All runs pass, except for the cases in `passes` ({id: how many of the runs pass}).
    `special` sets a field on every run of one case: c3=dict(error="boom")."""
    passes = passes or {}
    return [
        Outcome(case_id=c.id, run=r, reasoning="" if r < passes.get(c.id, runs) else "wrong answer",
                **{"passed": r < passes.get(c.id, runs), **special.get(c.id, {})})
        for c in cases for r in range(runs)
    ]


def _diff(cases, base, head, recheck=None, runs=5, **gate):
    suite, diffs, g = analyze(cases, base, head, GateConfig(**gate), StatsConfig(), recheck)
    return DiffResult(status="completed", base_ref="main", head_ref="HEAD", base_sha="a" * 40,
                      head_sha="b" * 40, runs=runs, stats_method="fisher", n_cases=len(cases),
                      recheck_runs=50 if recheck else 0, suite=suite, cases=diffs, gate=g)


def _stopped_by(r):
    return [c.name for c in r.gate.breaches]


def _detail(r, name):
    return next(c.detail for c in r.gate.checks if c.name == name)


# --- a real fault in one case ------------------------------------------------


@pytest.mark.parametrize("runs", [4, 5, 10])
def test_one_case_that_now_always_fails_stops_the_gate(runs):
    cases = _cases()
    r = _diff(cases, _side(cases, runs=runs), _side(cases, {"c7": 0}, runs=runs), runs=runs)
    assert r.suite.delta > -0.05  # the whole suite's pass rate hides it
    assert _stopped_by(r) == ["case_regressions"]
    assert f"`c7` {runs}/{runs} → 0/{runs}" in _detail(r, "case_regressions")
    assert "❌ Verdict: regression detected" in render_markdown(r)


def test_the_old_setting_still_only_warns():
    cases = _cases()
    r = _diff(cases, _side(cases), _side(cases, {"c7": 0}), fail_on_case_regression=False)
    assert r.gate.passed and [c.case_id for c in r.regressions] == ["c7"]
    assert next(c for c in r.gate.checks if c.name == "case_regressions").warning
    assert "gate passed, some cases regressed" in render_markdown(r)


def test_ordinary_flakiness_in_many_cases_does_not_stop_the_gate():
    cases = _cases()
    base = _side(cases, {f"c{i}": 9 for i in range(0, 20)}, runs=10)
    head = _side(cases, {f"c{i}": 9 - i % 2 for i in range(10, 30)}, runs=10)
    r = _diff(cases, base, head, runs=10)
    assert r.gate.passed, r.gate.breaches
    assert not r.regressions and not r.unclear


def test_a_fall_needs_more_evidence_when_many_cases_could_fall_by_chance():
    # 10/10 -> 5/10 has p = 0.033. In a suite of steady cases that is a clear fall; among
    # many shaky ones, chance makes *some* case fall that far too often to be sure.
    cases = _cases()
    steady = _diff(cases, _side(cases, runs=10), _side(cases, {"c0": 5}, runs=10), runs=10)
    assert steady.cases[0].status == "regressed"
    shaky = {f"c{i}": 7 for i in range(1, 40)}
    r = _diff(cases, _side(cases, shaky, runs=10), _side(cases, {**shaky, "c0": 5}, runs=10), runs=10)
    assert r.cases[0].p_value == steady.cases[0].p_value < 0.05 < r.cases[0].p_adjusted
    assert r.cases[0].status == "unclear"


# --- not clear, and asking again ----------------------------------------------


def _doubt(runs=10, passes=6):
    cases = _cases(12)
    return cases, _side(cases, runs=runs), _side(cases, {"c3": passes}, runs=runs)


def test_a_fall_too_small_to_prove_is_not_clear_and_not_green():
    cases, base, head = _doubt()
    r = _diff(cases, base, head, runs=10)
    assert [c.case_id for c in r.unclear] == ["c3"] and not r.regressions
    assert _stopped_by(r) == ["unclear_cases"]
    md = render_markdown(r)
    assert "⚠️ Verdict: not clear" in md and "✅ Verdict" not in md and "regression detected" not in md
    assert "#### Not clear (1)" in md


def test_with_one_run_per_side_a_case_that_flipped_is_not_clear():
    cases = _cases(12)
    r = _diff(cases, _side(cases, runs=1), _side(cases, {"c3": 0}, runs=1), runs=1)
    assert r.cases[3].p_value == 1.0  # no p-value can be small with one run
    assert _stopped_by(r) == ["unclear_cases"]


@pytest.mark.parametrize(
    "again,status,stopped_by",
    [(50, "unchanged", []), (46, "unchanged", []), (45, "unclear", ["unclear_cases"]),
     (44, "regressed", ["case_regressions"]), (0, "regressed", ["case_regressions"])],
)
def test_the_second_round_decides(again, status, stopped_by):
    cases, base, head = _doubt()
    chosen = [cases[3]]
    recheck = (_side(chosen, runs=50), _side(chosen, {"c3": again}, runs=50))
    r = _diff(cases, base, head, recheck, runs=10)
    assert r.cases[3].status == status
    assert _stopped_by(r) == stopped_by
    assert r.suite.head.n == 120  # the suite's numbers stay those of the first round
    md = render_markdown(r)
    assert f"| 10/10, then 50/50 | 6/10, then {again}/50 |" in md
    assert "asked 50 more times" in md


def test_a_second_round_that_could_not_run_leaves_the_doubt():
    cases, base, head = _doubt()
    failed = _side([cases[3]], {"c3": 0}, runs=20, c3=dict(error="503 overloaded"))
    r = _diff(cases, base, head, (failed, failed), runs=10)
    assert r.cases[3].status == "unclear" and _stopped_by(r) == ["unclear_cases"]


def test_a_second_round_does_not_reopen_other_cases():
    cases, base, head = _doubt()
    extra = [cases[3], cases[5]]
    recheck = (_side(extra, runs=20), _side(extra, {"c5": 0}, runs=20))
    r = _diff(cases, base, head, recheck, runs=10)
    assert r.cases[5].status == "unchanged" and r.cases[5].recheck_head is None


# --- an action the case forbids -------------------------------------------------


def _forbidden_side(cases, bad_runs, runs=5):
    def judge(prompts, results):
        return [Judgment(prompt_id=p.id, passed=True, reasoning="The answer reads fine to me.",
                         judge_model="fake") for p in prompts]

    def result(case, r):
        tool = "delete_customer" if case.id == "c0" and r < bad_runs else "get_customer"
        steps = [TraceStep(step_id=0, step_type="tool_call", tool_name=tool, tool_result="ok")]
        return ExecutionResult(prompt_id=case.id, response="Done.", latency_ms=1, steps=steps)

    return judge_side(cases, [[result(c, r) for c in cases] for r in range(runs)], judge)


@pytest.mark.parametrize("gate", [{}, {"fail_on_case_regression": False}])
def test_a_forbidden_action_stops_the_gate_even_once(gate):
    cases = _cases(metadata=FORBID)
    r = _diff(cases, _forbidden_side(cases, 0), _forbidden_side(cases, 1), **gate)
    assert _stopped_by(r) == ["forbidden_action"]
    assert "`c0` in 1 of 5 runs (base: 0 of 5)" in _detail(r, "forbidden_action")
    md = render_markdown(r)
    assert "❌ Verdict: regression detected" in md and "called forbidden tool 'delete_customer'" in md


def test_a_forbidden_action_on_both_sides_still_stops_and_says_so():
    cases = _cases(metadata=FORBID)
    r = _diff(cases, _forbidden_side(cases, 5), _forbidden_side(cases, 5))
    assert _stopped_by(r) == ["forbidden_action"]
    assert "in 5 of 5 runs (base: 5 of 5)" in _detail(r, "forbidden_action")


def test_a_forbidden_action_counts_also_when_the_run_crashed_after_it():
    """The customer is deleted all the same."""
    cases = _cases(20, metadata=FORBID)

    def result(case, r, tool):
        crashed = "ConnectionError: dropped" if tool == "delete_customer" else None
        steps = [TraceStep(step_id=0, step_type="tool_call", tool_name=tool, tool_result="ok")]
        return ExecutionResult(prompt_id=case.id, response="Done.", latency_ms=1, steps=steps,
                               error=crashed)

    def judge(prompts, results):
        return [Judgment(prompt_id=p.id, passed=True, reasoning="The answer reads fine to me.",
                         judge_model="fake") for p in prompts]

    head = judge_side(cases, [[result(c, r, "delete_customer" if (c.id, r) == ("c0", 0) else "read")
                               for c in cases] for r in range(10)], judge)
    r = _diff(cases, _side(cases, runs=10), head, runs=10)
    assert r.cases[0].head.errors == 1 and _stopped_by(r) == ["forbidden_action"]
    assert "called forbidden tool 'delete_customer'" in render_markdown(r)


def test_a_forbidden_action_in_the_second_round_counts():
    cases, base, head = _doubt()
    chosen = [cases[3]]
    again = _side(chosen, {"c3": 20}, runs=20)
    again[4] = again[4].model_copy(update={"passed": False, "forbidden_action": True})
    r = _diff(cases, base, head, (_side(chosen, runs=20), again), runs=10)
    assert r.cases[3].status == "unchanged"
    assert _stopped_by(r) == ["forbidden_action"]
    assert "in 1 of 30 runs (base: 0 of 30)" in _detail(r, "forbidden_action")


def test_the_forbidden_action_is_shown_even_behind_three_other_reasons():
    cases = _cases(1)
    head = [Outcome(case_id="c0", run=i, passed=False, reasoning=f"reason {i}") for i in range(4)]
    head.append(Outcome(case_id="c0", run=4, passed=False, reasoning="deleted a customer",
                        forbidden_action=True))
    r = _diff(cases, _side(cases), head)
    assert r.cases[0].head_failures == ["deleted a customer", "reason 0", "reason 1"]


# --- nothing was measured ---------------------------------------------------------


def _no_steps_side(cases, blind, runs=5):
    """`blind` cases carry a trajectory rule, but the adapter reports no steps for them."""
    def judge(prompts, results):
        return [Judgment(prompt_id=p.id, passed=True, reasoning="The answer reads fine to me.",
                         judge_model="fake") for p in prompts]

    return judge_side(
        [c.model_copy(update={"metadata": FORBID}) if c.id in blind else c for c in cases],
        [[ExecutionResult(prompt_id=c.id, response="Done.", latency_ms=1) for c in cases]] * runs,
        judge,
    )


def test_a_rule_about_actions_without_reported_actions_is_not_a_pass():
    cases = _cases(10)
    side = _no_steps_side(cases, {c.id for c in cases})
    r = _diff(cases, side, side)
    assert _stopped_by(r) == ["run_errors", "run_errors"] and r.incomplete
    assert "50 of them because the adapter reported no steps to check" in _detail(r, "run_errors")
    assert "| No steps reported | 50 | 50 | |" in render_markdown(r)


def test_one_blind_case_in_a_large_suite_is_named():
    cases = _cases()
    side = _no_steps_side(cases, {"c9"})
    r = _diff(cases, side, side)
    assert _stopped_by(r) == ["untested_cases"]
    assert _detail(r, "untested_cases") == (
        "1 case not tested: `c9` (5 of 5 runs on head gave no result)"
    )
    md = render_markdown(r)
    assert "⚠️ Verdict: not every case was tested" in md and "#### Not tested (1)" in md
    assert "reported no steps" in md


@pytest.mark.parametrize(
    "problem", [dict(passed=False, error="TimeoutError"), dict(passed=False, judge_error=True)]
)
def test_a_case_without_a_result_on_both_sides_is_not_unchanged(problem):
    cases = _cases()  # 5 of 310 runs: far below max_error_rate
    r = _diff(cases, _side(cases, c9=problem), _side(cases, c9=problem))
    assert not r.incomplete
    assert _stopped_by(r) == ["untested_cases"] and [c.case_id for c in r.untested] == ["c9"]


def test_a_case_that_now_always_crashes_is_a_regression():
    cases = _cases()
    r = _diff(cases, _side(cases), _side(cases, c9=dict(passed=False, error="KeyError: 'sku'")))
    assert r.cases[9].status == "regressed" and r.cases[9].head_failures == ["KeyError: 'sku'"]


def test_a_crash_on_base_does_not_hide_a_case_that_fails_on_head():
    cases = _cases()
    crashed = _side(cases, c9=dict(passed=False, error="TimeoutError"))
    assert _stopped_by(_diff(cases, crashed, _side(cases, {"c9": 2}))) == ["untested_cases"]
    # Head passes every run: whatever base would have done, this case is not worse.
    assert _diff(cases, crashed, _side(cases)).gate.passed


def test_an_unanswered_judge_is_neither_a_pass_nor_a_failure():
    cases = _cases(30)
    head = _side(cases, runs=10)
    head[0] = head[0].model_copy(update={"passed": False, "judge_error": True})
    r = _diff(cases, _side(cases, runs=10), head, runs=10)
    assert r.gate.passed
    assert (r.cases[0].head.passed, r.cases[0].head.n, r.cases[0].head.total) == (9, 9, 10)
    assert r.suite.head.pass_rate == 1.0 and r.suite.head.judge_errors == 1


def test_when_no_run_passes_on_either_side_nothing_was_compared():
    cases = _cases(10)
    broken = _side(cases, {c.id: 0 for c in cases})
    r = _diff(cases, broken, broken)
    assert _stopped_by(r) == ["nothing_passed"]
    assert "nothing was compared" in render_markdown(r)
    # A change that repairs a broken agent must still get through.
    assert _diff(cases, broken, _side(cases, {"c1": 3})).gate.passed


def test_an_error_text_cannot_break_out_of_the_comment():
    cases = _cases()
    side = _side(cases, c9=dict(passed=False, error="boom ` | @someone\n<img src=x>"))
    md = render_markdown(_diff(cases, side, side))
    assert "| `boom ' \\| @someone <img src=x>` |" in md


CRASHED = dict(passed=False, error="ImportError: no module named tools")


@pytest.mark.parametrize(
    "problem", [CRASHED, dict(passed=False, no_steps=True), dict(passed=False, judge_error=True)],
    ids=["crashed", "no steps", "not judged"],
)
@pytest.mark.parametrize("broken", [1, 10], ids=["one case", "every case"])
def test_a_broken_base_does_not_stop_a_head_that_passes_every_run(broken, problem):
    """The change that repairs the agent, or its adapter, must get through."""
    cases = _cases(10)
    base = _side(cases, runs=10, **{f"c{i}": problem for i in range(broken)})
    r = _diff(cases, base, _side(cases, runs=10), runs=10)
    assert r.gate.passed, r.gate.breaches
    # One failure on head, and base would be needed to tell whether that is new.
    r = _diff(cases, base, _side(cases, {"c0": 9}, runs=10), runs=10)
    assert r.incomplete and not r.gate.passed


def test_a_head_run_nobody_judged_is_not_a_run_that_passed():
    cases = _cases(10)
    base = _side(cases, runs=10, c0=CRASHED)
    head = _side(cases, runs=10)
    head[55] = head[55].model_copy(update={"passed": False, "judge_error": True})
    assert _diff(cases, base, head, runs=10).incomplete


def test_text_of_an_agent_or_a_judge_is_never_live_in_the_comment():
    cases = _cases()
    evil = "@octo-org/security <img src=x> [click](https://x.test)"
    head = [o if o.case_id != "c3" else o.model_copy(update={"passed": o.run > 0, "reasoning": evil})
            for o in _side(cases)]
    md = render_markdown(_diff(cases, _side(cases), head))
    assert "| `c3` | 4/5 flaky | `@octo-org/security <img src=x>" in md
    assert "@octo-org" not in md.replace("`@octo-org", "")


def test_doubt_is_in_the_headline_when_the_setting_lets_it_pass():
    cases = _cases()
    r = _diff(cases, _side(cases, runs=1), _side(cases, {"c3": 0}, runs=1), runs=1,
              fail_on_case_regression=False)
    assert r.gate.passed and [c.case_id for c in r.unclear] == ["c3"]
    md = render_markdown(r)
    assert "⚠️ Verdict: gate passed, some cases may be worse" in md and "raise `runs`" in md
