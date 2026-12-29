"""End to end: a case that looks worse is asked again, on both refs, before anyone is told.

Real git worktrees and the real side runner. The judge is scripted: it recognises head by
its prompt text and decides how many of the "late" answers pass in each round.
"""

import json

import pytest
from click.testing import CliRunner

import verdict.ci.diff as ci_diff
from tests.integration.test_verdict_diff_git import AGENT, CASES, _commit, _git
from verdict.cli import main
from verdict.models.schemas import Judgment

CONFIG = """
target: agent.py:Agent
suite: evals/core.jsonl
runs: 10
recheck_runs: {recheck}
"""


class ScriptedJudge:
    """Passes everything, except the first `failures[round]` answers of head to "late"."""

    def __init__(self, first, second=0):
        self.left = [first, second]
        self.asked: list[str] = []

    def __call__(self, prompts, results):
        by_id = {r.prompt_id: r for r in results}
        out = []
        for p in prompts:
            head = "Be brief" in by_id[p.id].response
            self.asked.append(f"{'head' if head else 'base'}:{p.id}")
            fails = False
            if head and p.id == "late":
                round_ = 0 if self.asked.count("head:late") <= 10 else 1
                fails = self.left[round_] > 0
                self.left[round_] -= fails
            out.append(Judgment(prompt_id=p.id, passed=not fails, judge_model="fake",
                                reasoning="It never states the 30 day window." if fails
                                else "It states the refund window."))
        return out


@pytest.fixture
def repo(tmp_path, monkeypatch):
    repo = tmp_path / "agent-repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _commit(repo, {
        "agent.py": AGENT,
        "verdict.yaml": CONFIG.format(recheck=50),
        "evals/core.jsonl": "\n".join(json.dumps(c) for c in CASES) + "\n",
        "prompts/system.txt": "Refunds are accepted within 30 days.",
    }, "base")
    _commit(repo, {"prompts/system.txt": "Be brief. Refunds within 30 days."}, "shorter")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-tests")
    # One judge thread, so the scripted failures land in a known round.
    real = ci_diff.judge_side
    monkeypatch.setattr(ci_diff, "judge_side", lambda c, r, j: real(c, r, j, max_workers=1))
    return repo


def _run(monkeypatch, repo, judge):
    monkeypatch.setattr(ci_diff, "llm_judge", lambda model: judge)
    result = CliRunner().invoke(main, ["diff", "--base", "main~1"], catch_exceptions=False)
    data = json.loads((repo / "verdict-diff.json").read_text())
    late = next(c for c in data["cases"] if c["case_id"] == "late")
    return result, data, late, (repo / "verdict-diff.md").read_text()


def test_bad_luck_is_cleared_by_asking_again(repo, monkeypatch):
    judge = ScriptedJudge(first=4)
    result, data, late, md = _run(monkeypatch, repo, judge)
    assert result.exit_code == 0, result.output
    assert "1 case looked worse; asking again, 50 runs per side" in " ".join(result.output.split())
    # 3 cases x 10 runs, then only the doubtful case, 50 times, on both sides.
    assert len(judge.asked) == 2 * (30 + 50)
    assert judge.asked.count("base:late") == judge.asked.count("head:late") == 60
    assert judge.asked.count("head:refund") == 10
    assert (late["status"], late["recheck_head"]["passed"]) == ("unchanged", 50)
    assert data["recheck_runs"] == 50 and data["suite"]["head"]["n"] == 30
    assert "✅ Verdict: no regression" in md and "| 10/10, then 50/50 | 6/10, then 50/50 |" in md


def test_a_real_fall_is_confirmed_by_asking_again(repo, monkeypatch):
    result, data, late, md = _run(monkeypatch, repo, ScriptedJudge(first=4, second=20))
    assert result.exit_code == 2, result.output
    assert late["status"] == "regressed" and data["gate"]["breaches"] == ["case_regressions"]
    assert "6/10, asked again 50/50 → 30/50" in " ".join(result.output.split())
    assert "❌ Verdict: regression detected" in md


def test_when_asking_again_fails_the_doubt_is_reported(repo, monkeypatch):
    real = ci_diff._run_side

    def flaky(checkout, config, runs, only=None):
        if only is not None:
            raise RuntimeError("target run failed in /tmp/x:\nTraceback …\nOSError: 503 overloaded")
        return real(checkout, config, runs, only)

    monkeypatch.setattr(ci_diff, "_run_side", flaky)
    result, data, late, md = _run(monkeypatch, repo, ScriptedJudge(first=4))
    assert result.exit_code == 2
    assert "Could not ask again: OSError: 503 overloaded" in result.output
    assert late["status"] == "unclear" and data["recheck_runs"] == 0
    assert "⚠️ Verdict: not clear" in md
    assert "1 case(s) looked worse and should have been asked again" in md
    assert "that run failed: `OSError: 503 overloaded`" in md


def test_a_clear_result_is_not_asked_again(repo, monkeypatch):
    judge = ScriptedJudge(first=10)
    result, data, late, _ = _run(monkeypatch, repo, judge)
    assert result.exit_code == 2 and late["status"] == "regressed"
    assert len(judge.asked) == 60 and data["recheck_runs"] == 0


def test_asking_again_can_be_turned_off(repo, monkeypatch):
    (repo / "verdict.yaml").write_text(CONFIG.format(recheck=0))
    judge = ScriptedJudge(first=4)
    result, _, late, md = _run(monkeypatch, repo, judge)
    assert result.exit_code == 2 and late["status"] == "unclear" and len(judge.asked) == 60
    assert "#### Not clear (1)" in md


def test_an_untested_case_is_named_with_its_error(repo, monkeypatch):
    agent = AGENT.replace(
        'system = Path("prompts/system.txt").read_text()',
        'system = Path("prompts/system.txt").read_text()\n'
        '        if prompt == "Hi":\n'
        '            raise RuntimeError("[/red] tool offline")',
    )
    config = CONFIG.format(recheck=50) + "gate: {max_error_rate: 0.5}\n"
    _commit(repo, {"agent.py": agent, "verdict.yaml": config}, "tool offline")
    _commit(repo, {"prompts/system.txt": "Refunds within 30 days."}, "prompt")
    result, data, _, md = _run(monkeypatch, repo, ScriptedJudge(first=0))
    assert result.exit_code == 2, result.output
    assert data["gate"]["breaches"] == ["untested_cases"]
    assert "[/red] tool offline" in result.output and "not every case was tested" in md
