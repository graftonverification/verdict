"""A judge's answer is a pass, a fail, or nothing. It is never guessed."""

import json
from types import SimpleNamespace

import pytest

from verdict.agents import judge as judge_mod
from verdict.agents import trace_judge
from verdict.llm import read_verdict
from verdict.models.schemas import ExecutionResult, TestPrompt
from verdict.models.trace_schemas import AgentTrace, TraceStep

REASON = "It never states the 30 day window."


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    from verdict.config import settings

    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    settings.get_settings.cache_clear()
    yield
    settings.get_settings.cache_clear()


class Client:
    """Gives the scripted answers in order, then repeats the last one."""

    def __init__(self, *answers):
        self.answers, self.asked, self.messages = list(answers), [], self

    def create(self, **kw):
        self.asked.append(kw["messages"][0]["content"])
        answer = self.answers[min(len(self.asked), len(self.answers)) - 1]
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(answer))],
                               usage=SimpleNamespace(input_tokens=1, output_tokens=1))


def _judge(monkeypatch, *answers):
    client = Client(*answers)
    monkeypatch.setattr(judge_mod, "get_client", lambda: client)
    prompt = TestPrompt(id="a", prompt="q", expected_behavior="e", category="correctness",
                        severity="low")
    result = ExecutionResult(prompt_id="a", response="r", latency_ms=1)
    [j] = judge_mod.judge_results([prompt], [result], judge_models=["m"])
    return j, client


@pytest.mark.parametrize(
    "value,expected", [(True, True), (False, False), ("true", True), (" False ", False)]
)
def test_a_verdict_may_be_written_as_text(monkeypatch, value, expected):
    j, client = _judge(monkeypatch, {"passed": value, "reasoning": REASON})
    assert (j.passed, len(client.asked)) == (expected, 1)
    assert "judge_error" not in j.metadata


@pytest.mark.parametrize("value", [None, "", "yes", "partly", 1, 0, [False]])
def test_anything_else_is_not_a_verdict(value):
    with pytest.raises(ValueError, match="no usable 'passed'"):
        read_verdict({"passed": value})


def test_an_answer_without_a_verdict_is_asked_for_once_more(monkeypatch):
    j, client = _judge(monkeypatch, {"score": 5, "reasoning": REASON},
                       {"passed": False, "reasoning": REASON})
    assert not j.passed and "judge_error" not in j.metadata
    assert '"passed" true or false' in client.asked[1]


def test_an_answer_that_never_has_a_verdict_is_a_judge_error_not_a_failure(monkeypatch):
    j, client = _judge(monkeypatch, {"score": 5, "reasoning": REASON})
    assert j.metadata["judge_error"] and len(client.asked) == 2


@pytest.mark.parametrize(
    "overall,passed,error", [("false", False, None), ("true", True, None), (None, False, True)]
)
def test_the_trace_judge_reads_its_verdict_the_same_way(monkeypatch, overall, passed, error):
    answer = {"overall_passed": overall, "reasoning": REASON, "failure_modes": [],
              "step_judgments": [{"step_id": 0, "passed": "false", "reasoning": REASON}]}
    monkeypatch.setattr(trace_judge, "get_client", lambda: Client(answer))
    trace = AgentTrace(agent_name="a", task="t", expected_behavior="e",
                       steps=[TraceStep(step_id=0, step_type="final_answer", llm_output="x")])
    [j] = trace_judge.judge_traces([trace], judge_models=["m"])
    assert (j.overall_passed, j.metadata.get("judge_error")) == (passed, error)
    assert error or not j.step_judgments[0].passed
