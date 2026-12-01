"""Where the agent's traces go, and the version metadata every trace carries.

agent.chat (one trace per question)
   ↓ MLflow tracing, to the environment's experiment (experiment_path)
Unity Catalog: <catalog>.<schema>.llmops_otel_spans / _logs / _annotations / _metrics
   (views llmops_trace_unified, llmops_trace_metadata for SQL)

Traces hold the questions, the retrieved documentation and the answers as they are: who can read them is
decided by the Unity Catalog privileges on these tables, not by the experiment (docs/lecture_4.md).
"""

import json
import os
import re
import subprocess
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import mlflow
from mlflow.entities import Experiment
from mlflow.entities.trace_location import UnityCatalog

from docs_curator.config import ProjectConfig

# Table prefix of the trace tables, the same in every environment's schema
TRACE_TABLE_PREFIX = "llmops"


class TraceDestinationError(RuntimeError):
    """The experiment doesn't send its traces to the environment's Unity Catalog schema."""


def trace_destination(config: ProjectConfig) -> UnityCatalog:
    """Return the Unity Catalog location the environment's traces must be stored in."""
    return UnityCatalog(config.catalog, config.schema, TRACE_TABLE_PREFIX)


def configure_tracing(config: ProjectConfig) -> Experiment:
    """Make the environment's experiment active and check that its traces go to Unity Catalog.

    The experiment and its trace location are provisioned per environment; this doesn't create or rebind
    them (a trace location is permanent). It refuses an experiment storing traces anywhere else, rather
    than writing the conversations to workspace experiment storage.
    """
    os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = config.warehouse_id
    experiment = mlflow.set_experiment(config.experiment_path)
    expected = trace_destination(config)
    location = experiment.trace_location
    if not isinstance(location, UnityCatalog) or (
        location.catalog_name,
        location.schema_name,
        location.table_prefix,
    ) != (expected.catalog_name, expected.schema_name, expected.table_prefix):
        raise TraceDestinationError(
            f"Experiment {config.experiment_path} stores traces in {location!r}, "
            f"expected {expected.catalog_name}.{expected.schema_name}.{expected.table_prefix}"
        )
    return experiment


@cache
def git_sha() -> str:
    """Commit of the running code: GIT_SHA when the deployment sets it, else the local checkout's."""
    if sha := os.environ.get("GIT_SHA"):
        return sha
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def package_version() -> str:
    """Installed version of the docs_curator package (version.txt at build time)."""
    try:
        return version("docs_curator")
    except PackageNotFoundError:
        return "unknown"


def version_tags(env: str, llm_endpoint: str, genie_space_id: str | None, deployment: str) -> dict[str, str]:
    """Tags identifying the code, configuration and deployment that produced a trace."""
    return {
        "git_sha": git_sha(),
        "package_version": package_version(),
        "env": env,
        "llm_endpoint": llm_endpoint,
        "genie_space_id": genie_space_id or "none",
        "deployment": deployment,
    }


def span_tree(trace: mlflow.entities.Trace) -> str:
    """Render the trace's spans as an indented tree: name, type, status and duration, in start order."""
    spans = sorted(trace.data.spans, key=lambda span: span.start_time_ns)
    parents = {span.span_id: span.parent_id for span in spans}

    def depth(span_id: str) -> int:
        parent = parents.get(span_id)
        return 0 if parent is None or parent not in parents else 1 + depth(parent)

    return "\n".join(
        f"{'  ' * depth(span.span_id)}{span.name}  {span.span_type}  {span.status.status_code.value}  "
        f"{(span.end_time_ns - span.start_time_ns) / 1e6:.0f} ms"
        for span in spans
    )


# Patterns masked in exported traces: emails, tokens, workspace hosts and numeric workspace or org ids
SECRET_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "<email>"),
    (re.compile(r"\b(dapi|dose|dkea)[0-9a-f]{20,}\b"), "<token>"),
    (re.compile(r"Bearer\s+[\w.\-]+"), "Bearer <token>"),
    (re.compile(r"https://[\w-]+\.cloud\.databricks\.com"), "https://<workspace-host>"),
    (re.compile(r"\b\d{15,16}\b"), "<id>"),
]


def _redact(value: object, identities: list[str], max_chars: int) -> object:
    """Mask secrets and identities in every string of a JSON-like value, and cut long strings."""
    if isinstance(value, dict):
        return {key: _redact(item, identities, max_chars) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item, identities, max_chars) for item in value]
    if not isinstance(value, str):
        return value
    for pattern, replacement in SECRET_PATTERNS:
        value = pattern.sub(replacement, value)
    for identity in identities:
        value = value.replace(identity, "<redacted>")
    if len(value) > max_chars:
        value = f"{value[:max_chars]}… [{len(value) - max_chars} more characters]"
    return value


def _parsed(value: object) -> object:
    """Decode the JSON strings (tool results, arguments) of span inputs and outputs, for reading."""
    if isinstance(value, str):
        try:
            return _parsed(json.loads(value))
        except json.JSONDecodeError:
            return value
    if isinstance(value, dict):
        return {key: _parsed(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_parsed(item) for item in value]
    return value


def _model_inputs(inputs: object) -> object:
    """Shorten a model call's inputs to the message count and the newest message (each call repeats them)."""
    if isinstance(inputs, dict) and isinstance(inputs.get("messages"), list) and inputs["messages"]:
        return {"messages": len(inputs["messages"]), "newest_message": inputs["messages"][-1]}
    return inputs


def sanitize_trace(trace: mlflow.entities.Trace, identities: list[str], max_chars: int = 400) -> dict[str, Any]:
    """Export a readable, shareable copy of a trace: its metadata and spans, secrets and identities masked.

    Long texts (documentation chunks, prompts) are cut to max_chars, and model calls keep only their newest
    input message (each call repeats the conversation): enough to see what a step received and returned, not
    a full copy of the conversation.

    Args:
        trace: The trace to export
        identities: Strings to mask wherever they appear, such as user, schema and service principal names
        max_chars: Longest string kept whole

    """
    spans = sorted(trace.data.spans, key=lambda span: span.start_time_ns)
    kept_attributes = ("finish_reason", "prompt_tokens", "completion_tokens")
    exported = {
        "trace": {
            "state": str(trace.info.state),
            "client_request_id": trace.info.client_request_id,
            "session": trace.info.trace_metadata.get("mlflow.trace.session"),
            "tags": {key: value for key, value in trace.info.tags.items() if not key.startswith("mlflow.")},
            "duration_ms": trace.info.execution_duration,
        },
        "span_tree": span_tree(trace).splitlines(),
        "spans": [
            {
                "name": span.name,
                "type": span.span_type,
                "status": span.status.status_code.value,
                "duration_ms": round((span.end_time_ns - span.start_time_ns) / 1e6),
                "inputs": (
                    _model_inputs(_parsed(span.inputs))
                    if span.span_type in ("LLM", "CHAT_MODEL")
                    else _parsed(span.inputs)
                ),
                # an embedding's vector says nothing to a reader
                "outputs": "<embedding vector>" if span.span_type == "EMBEDDING" else _parsed(span.outputs),
                "attributes": {
                    key: (span.attributes or {})[key] for key in kept_attributes if key in (span.attributes or {})
                },
                "exceptions": [event.attributes for event in span.events if event.name == "exception"],
            }
            for span in spans
        ],
    }
    return _redact(exported, identities, max_chars)
