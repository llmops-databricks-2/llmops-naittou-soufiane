"""Tests for the agent's traces: span tree, trace metadata, errors made visible, and the destination check."""

import json
from types import SimpleNamespace

import mlflow
import pytest
from mlflow.entities import SpanStatusCode
from mlflow.entities.trace_location import UnityCatalog

from docs_curator import tracing
from docs_curator.agent import DocsCuratorAgent
from docs_curator.mcp import ToolInfo


class FakeLLMAgent(DocsCuratorAgent):
    """Agent whose model calls are scripted but still traced, as the real call_llm is."""

    def __init__(self, script: list[dict], **kwargs: object) -> None:
        echo = ToolInfo(name="echo", spec={"type": "function"}, exec_fn=lambda value="": f"echo:{value}")

        def fail() -> str:
            raise RuntimeError("tool down")

        broken = ToolInfo(name="broken", spec={"type": "function"}, exec_fn=fail)
        super().__init__(None, "chat", "system prompt", [echo, broken], **kwargs)
        self.script = script

    @mlflow.trace(span_type="LLM")
    def call_llm(self, messages: list[dict], allow_tools: bool = True) -> dict | None:
        """Return the next scripted message."""
        return self.script.pop(0)


def tool_call(name: str, arguments: dict) -> dict:
    """Build an assistant message calling one tool."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}],
    }


class BrokenMemory:
    """Session store whose table rejects every insert, like a table copied without its id default."""

    def load_messages(self, session_id: str) -> list[dict]:
        """Return no history."""
        return []

    def save_messages(self, session_id: str, messages: list[dict]) -> None:
        """Fail like the NOT NULL violation."""
        raise RuntimeError('null value in column "id" violates not-null constraint')


def last_trace() -> mlflow.entities.Trace:
    """Return the trace of the last chat."""
    return mlflow.get_trace(mlflow.get_last_active_trace_id())


def test_chat_is_one_trace_with_a_span_per_step() -> None:
    """The AGENT root holds the memory, model, tool and sources spans, with session and version metadata."""
    agent = FakeLLMAgent(
        [tool_call("echo", {"value": "x"}), {"role": "assistant", "content": "answer"}],
        memory=SimpleNamespace(load_messages=lambda s: [], save_messages=lambda s, m: None),
        trace_tags={"git_sha": "abc123", "package_version": "0.0.5"},
    )
    agent.chat("How?", session_id="s-1", request_id="req-1")

    trace = last_trace()
    spans = {span.name: span for span in trace.data.spans}
    assert set(spans) == {"docs_curator.chat", "memory_load", "call_llm", "tool:echo", "add_sources", "memory_save"}
    root = spans["docs_curator.chat"]
    assert root.span_type == "AGENT" and root.parent_id is None
    assert root.outputs == {"answer": "answer", "tool_calls": ["echo"]}
    assert spans["tool:echo"].span_type == "TOOL" and spans["tool:echo"].outputs == "echo:x"
    assert trace.info.client_request_id == "req-1"
    assert trace.info.trace_metadata["mlflow.trace.session"] == "s-1"
    assert trace.info.tags["git_sha"] == "abc123"
    assert trace.info.tags["package_version"] == "0.0.5"


def test_request_id_defaults_to_a_new_id() -> None:
    """Every trace gets a client request id, even when the caller gives none."""
    FakeLLMAgent([{"role": "assistant", "content": "hi"}]).chat("Hello")
    assert last_trace().info.client_request_id


def test_failed_tool_marks_its_span_error_but_the_turn_answers() -> None:
    """The model gets the error as a result, and the trace shows which tool failed."""
    agent = FakeLLMAgent([tool_call("broken", {}), {"role": "assistant", "content": "sorry"}])
    assert agent.chat("q").answer == "sorry"
    span = next(span for span in last_trace().data.spans if span.name == "tool:broken")
    assert span.status.status_code == SpanStatusCode.ERROR
    assert span.outputs == {"error": "RuntimeError: tool down"}


def test_failed_memory_save_is_visible_in_the_trace() -> None:
    """A session that can't be saved still answers, and memory_save is ERROR with the exception recorded."""
    agent = FakeLLMAgent([{"role": "assistant", "content": "a"}], memory=BrokenMemory())
    assert agent.chat("q", session_id="s-2").answer == "a"
    span = next(span for span in last_trace().data.spans if span.name == "memory_save")
    assert span.status.status_code == SpanStatusCode.ERROR
    assert any("not-null" in str(event.attributes) for event in span.events)


def test_history_argument_replaces_memory() -> None:
    """Evaluation cases replay their earlier turns without loading Lakebase memory."""
    agent = FakeLLMAgent([{"role": "assistant", "content": "a"}], memory=BrokenMemory())
    agent.chat("follow-up", history=[{"role": "user", "content": "first"}])
    assert "memory_load" not in {span.name for span in last_trace().data.spans}


def config(**overrides: str) -> SimpleNamespace:
    """Build a config with the fields configure_tracing reads."""
    values = {
        "catalog": "llmops_dev",
        "schema": "me",
        "warehouse_id": "wh",
        "experiment_path": "/llmops/me-dev",
    }
    return SimpleNamespace(**(values | overrides))


@pytest.mark.parametrize(
    ("location", "ok"),
    [
        (UnityCatalog("llmops_dev", "me", "llmops"), True),
        (UnityCatalog("llmops_dev", "other", "llmops"), False),
        (None, False),
    ],
)
def test_configure_tracing_requires_the_environment_schema(
    monkeypatch: pytest.MonkeyPatch, location: UnityCatalog | None, ok: bool
) -> None:
    """Traces may only go to the environment's own UC schema, never to workspace experiment storage."""
    experiment = SimpleNamespace(trace_location=location)
    monkeypatch.setattr(tracing.mlflow, "set_experiment", lambda name: experiment)
    if ok:
        assert tracing.configure_tracing(config()) is experiment
    else:
        with pytest.raises(tracing.TraceDestinationError):
            tracing.configure_tracing(config())


def test_version_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    """The deployment's GIT_SHA wins over the checkout."""
    tracing.git_sha.cache_clear()
    monkeypatch.setenv("GIT_SHA", "deadbeef")
    tags = tracing.version_tags("dev", "chat", None, "notebook")
    tracing.git_sha.cache_clear()
    assert tags["git_sha"] == "deadbeef"
    assert tags["genie_space_id"] == "none"
    assert set(tags) == {"git_sha", "package_version", "env", "llm_endpoint", "genie_space_id", "deployment"}


def test_span_tree_indents_children() -> None:
    """The root is first and unindented, its children indented under it."""
    FakeLLMAgent([{"role": "assistant", "content": "hi"}]).chat("Hello")
    lines = tracing.span_tree(last_trace()).splitlines()
    assert lines[0].startswith("docs_curator.chat  AGENT  OK")
    assert all(line.startswith("  ") for line in lines[1:])


def test_sanitize_trace_masks_secrets_and_identities() -> None:
    """Exported traces keep the steps but not emails, tokens, hosts, ids or named identities."""
    agent = FakeLLMAgent(
        [
            tool_call("echo", {"value": "mail jane.doe@example.com, token dapi0123456789abcdef0123456789ab"}),
            {
                "role": "assistant",
                "content": "See https://dbc-1234-abcd.cloud.databricks.com/?o=7474650248888668 "
                "for llmops_dev.jane_doe.docs " + "x" * 1000,
            },
        ]
    )
    agent.chat("q", request_id="req-9")
    exported = tracing.sanitize_trace(last_trace(), identities=["jane_doe"], max_chars=200)
    text = json.dumps(exported)
    for secret in ("jane.doe@example.com", "dapi0123", "dbc-1234-abcd", "7474650248888668", "jane_doe"):
        assert secret not in text
    assert "<email>" in text and "<token>" in text and "<workspace-host>" in text and "<redacted>" in text
    assert "more characters]" in text
    assert [span["name"] for span in exported["spans"]][:2] == ["docs_curator.chat", "call_llm"]
    assert exported["trace"]["client_request_id"] == "req-9"
