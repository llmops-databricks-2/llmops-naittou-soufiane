"""Tests for production monitoring: reading turns from traces, production scorers, sampling, the SQL."""

import json

import mlflow
import pytest
from mlflow.entities import Feedback

from docs_curator import monitoring
from docs_curator.agent import FALLBACK_ANSWER, DocsCuratorAgent
from docs_curator.config import ProjectConfig, TokenPrices
from docs_curator.mcp import ToolInfo

PAGE = "https://docs.databricks.com/aws/en/dev-tools/bundles/run-as"


class ScriptedAgent(DocsCuratorAgent):
    """Agent with a search tool returning one page, and scripted model answers."""

    def __init__(self, script: list[dict]) -> None:
        search = ToolInfo(
            name="search_docs",
            spec={"type": "function"},
            exec_fn=lambda query="": json.dumps([{"title": "Run as", "url": PAGE, "text": "run_as: ..."}]),
        )
        super().__init__(None, "chat", "system prompt", [search])
        self.script = script

    @mlflow.trace(span_type="LLM")
    def call_llm(self, messages: list[dict], allow_tools: bool = True) -> dict | None:
        """Return the next scripted message."""
        return self.script.pop(0)


def search_then(answer: str) -> list[dict]:
    """Script a search followed by an answer."""
    call = {"id": "1", "type": "function", "function": {"name": "search_docs", "arguments": '{"query": "run_as"}'}}
    return [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "assistant", "content": answer}]


def traced(script: list[dict], question: str = "Run as an SP?") -> mlflow.entities.Trace:
    """Run one chat and return its trace."""
    ScriptedAgent(script).chat(question)
    return mlflow.get_trace(mlflow.get_last_active_trace_id())


def test_turn_from_trace_reads_question_answer_and_tools() -> None:
    """The production turn is rebuilt from the chat and tool spans."""
    turn = monitoring.turn_from_trace(traced(search_then(f"Use run_as ([Run as]({PAGE})).")))
    assert turn.question == "Run as an SP?"
    assert turn.answer.startswith("Use run_as")
    assert turn.tools_called == ["search_docs"]
    assert PAGE in turn.tool_results[0]


def test_production_code_checks_pass_a_grounded_answer() -> None:
    """A searched answer linking a retrieved page passes both code checks."""
    trace = traced(search_then(f"Use run_as ([Run as]({PAGE}))."))
    assert monitoring.production_cited_urls(trace=trace).value is True
    assert monitoring.production_answered_with_source(trace=trace).value is True


def test_production_code_checks_catch_invented_link_and_fallback() -> None:
    """An invented link fails cited_urls_retrieved; the fallback answer fails answered_with_source."""
    invented = traced(search_then("See [x](https://docs.databricks.com/made-up)."))
    assert monitoring.production_cited_urls(trace=invented).value is False
    fallback = traced([{"role": "assistant", "content": FALLBACK_ANSWER}])
    assert monitoring.production_answered_with_source(trace=fallback).value is False


def test_no_tool_answers_need_no_source() -> None:
    """A greeting answered without tools passes answered_with_source without a link."""
    greeting = traced([{"role": "assistant", "content": "Hello! I answer bundles and jobs questions."}], "Hi")
    assert monitoring.production_answered_with_source(trace=greeting).value is True


def test_grounded_answer_feeds_the_judge_from_the_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    """The judge receives the question, the answer and the tool results read from the trace."""
    seen = {}

    def fake_make_judge(**kwargs: object) -> object:
        def judge(inputs: dict, outputs: dict) -> Feedback:
            seen.update(inputs=inputs, outputs=outputs)
            return Feedback(name="grounded_answer", value="pass", rationale="supported")

        return judge

    monkeypatch.setattr(monitoring, "make_judge", fake_make_judge)
    scorer = monitoring.grounded_answer_scorer("chat")
    feedback = scorer(trace=traced(search_then(f"Use run_as ([Run as]({PAGE})).")))
    assert feedback.value == "pass"
    assert seen["inputs"] == {"question": "Run as an SP?"}
    assert seen["outputs"]["tools_called"] == ["search_docs"]


def test_judge_sample_is_stable_and_proportional() -> None:
    """The same trace is always in or out; about the configured share of traces is in."""
    ids = [f"tr-{n}" for n in range(4000)]
    share = sum(monitoring.in_judge_sample(trace_id, 0.1) for trace_id in ids) / len(ids)
    assert 0.08 < share < 0.12
    assert all(monitoring.in_judge_sample(trace_id, 1.0) for trace_id in ids[:50])
    assert not any(monitoring.in_judge_sample(trace_id, 0.0) for trace_id in ids[:50])
    assert monitoring.in_judge_sample("tr-7", 0.1) == monitoring.in_judge_sample("tr-7", 0.1)


def config() -> ProjectConfig:
    """Build a config with the fields the SQL reads."""
    return ProjectConfig(
        catalog="llmops_dev",
        schema="me",
        volume="v",
        llm_endpoint="chat",
        embedding_endpoint="embed",
        experiment_path="/x",
        warehouse_id="wh",
        lakebase_project_id="lb",
        token_prices=TokenPrices(input_usd_per_million=0.15, output_usd_per_million=0.6),
    )


def test_view_sql_selects_the_environments_app_traces_and_prices() -> None:
    """The view reads App traces of one environment, prices tokens, hashes users, and has every score."""
    sql = monitoring.monitoring_view_sql(config(), "acc")
    assert "`llmops_dev`.`me`.`docs_curator_monitoring_live`" in sql
    assert "= 'app'" in sql and "= 'acc'" in sql
    assert "p.prompt_tokens * 0.15 + p.completion_tokens * 0.6" in sql
    assert "sha2(split_part(p.session_id, '/', 1), 256)" in sql
    assert "AS is_complete" in sql
    for name in monitoring.PRODUCTION_SCORERS:
        assert f"AS {name}" in sql


def test_view_needs_prices() -> None:
    """Without token prices the cost can't be estimated: the view isn't created."""
    without = config().model_copy(update={"token_prices": None})
    with pytest.raises(ValueError):
        monitoring.monitoring_view_sql(without, "dev")


def test_pending_sql_skips_evaluated_traces() -> None:
    """Pending traces are App traces of the environment without the first production feedback."""
    sql = monitoring.pending_traces_sql(config(), "dev")
    assert "NOT EXISTS" in sql and "'cited_urls_retrieved'" in sql and "= 'dev'" in sql
