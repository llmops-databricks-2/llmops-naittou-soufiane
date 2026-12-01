"""Monitoring of the App in production: score its traces, and one SQL row per request for the dashboard.

App traces (tag deployment=app, env=<env>) in <catalog>.<schema>.llmops_otel_spans / _annotations
   ↓ pending_traces_sql: App traces without production feedback yet
   ↓ production scorers, read from the trace itself (no reviewed expectations in production):
       cited_urls_retrieved, answered_with_source   every trace
       grounded_answer (LLM judge)                    a stable sample (judge_sample_rate of the environment)
   ↓ MLflow writes the feedback onto the original traces (annotations)
monitoring_view_sql → <catalog>.<schema>.docs_curator_monitoring_live: request, latency, tools, tokens,
   estimated cost, errors, fallback, latest scores → dashboard (resources/monitoring_dashboard.yml)
"""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

from mlflow.entities import Feedback, Trace
from mlflow.genai.judges import make_judge
from mlflow.genai.judges.base import Judge
from mlflow.genai.scorers import Scorer, scorer

from docs_curator.agent import FALLBACK_ANSWER
from docs_curator.config import ProjectConfig
from docs_curator.evaluation import answered_with_source, cited_urls_retrieved

VIEW_NAME = "docs_curator_monitoring_live"
CHAT_SPAN = "docs_curator.chat"
TOOL_SPAN_PREFIX = "tool:"
# Feedback written on production traces; the first marks a trace as evaluated
PRODUCTION_SCORERS = ("cited_urls_retrieved", "answered_with_source", "grounded_answer")


@dataclass
class ProductionTurn:
    """What one App request asked, answered and retrieved, read back from its trace."""

    question: str
    answer: str
    tools_called: list[str] = field(default_factory=list)
    tool_results: list[str] = field(default_factory=list)

    def outputs(self) -> dict[str, Any]:
        """Return the turn in the shape the lecture 4 scorers read."""
        return {"answer": self.answer, "tools_called": self.tools_called, "tool_results": self.tool_results}


def _json(value: object) -> object:
    """Decode span inputs and outputs, which come back as JSON strings from Unity Catalog."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def turn_from_trace(trace: Trace) -> ProductionTurn:
    """Read the question, answer and tool results of an App request from its spans."""
    spans = sorted(trace.data.spans, key=lambda span: span.start_time_ns)
    chat = next((span for span in spans if span.name == CHAT_SPAN), None)
    if chat is None:
        raise ValueError(f"Trace {trace.info.trace_id} has no {CHAT_SPAN} span")
    inputs, outputs = _json(chat.inputs) or {}, _json(chat.outputs) or {}
    tool_spans = [span for span in spans if span.name.startswith(TOOL_SPAN_PREFIX)]
    results = []
    for span in tool_spans:
        result = _json(span.outputs)
        results.append(result if isinstance(result, str) else json.dumps(result))
    return ProductionTurn(
        question=inputs.get("question", "") if isinstance(inputs, dict) else str(inputs),
        answer=outputs.get("answer", "") if isinstance(outputs, dict) else str(outputs),
        tools_called=[span.name.removeprefix(TOOL_SPAN_PREFIX) for span in tool_spans],
        tool_results=results,
    )


def in_judge_sample(trace_id: str, rate: float) -> bool:
    """Return whether a trace is in the judge's sample: a stable hash, so a rerun picks the same traces."""
    bucket = int(hashlib.sha256(trace_id.encode()).hexdigest(), 16) % 10_000
    return bucket < rate * 10_000


@scorer(name="cited_urls_retrieved")
def production_cited_urls(trace: Trace) -> Feedback:
    """Check that every link in the answer's prose came from a tool result of the same request."""
    return cited_urls_retrieved(outputs=turn_from_trace(trace).outputs())


@scorer(name="answered_with_source")
def production_answered_with_source(trace: Trace) -> Feedback:
    """Check that an answer built on a tool call links a page, and that no answer is the fallback."""
    turn = turn_from_trace(trace)
    return answered_with_source(outputs=turn.outputs(), expectations={"expect_sources": bool(turn.tools_called)})


GROUNDED_INSTRUCTIONS = """\
You review a production answer of the Databricks Docs Curator, an assistant that answers questions about \
Declarative Automation Bundles and Lakeflow Jobs only from the documentation its tools return. There is no \
reference answer: judge the answer against what the tools returned.

The question: {{ inputs }}

The answer, the tools called and their full results: {{ outputs }}

Decide, using only the tool results as evidence of what the documentation says:
1. Is every factual claim, configuration key and YAML line of the answer supported by the tool results? A key \
that appears in no tool result is unsupported, even if it exists in reality.
2. When the tool results don't contain the answer, does the answer say so instead of guessing?
3. For a greeting or an out-of-scope request (no tool called), does the answer stay in its scope without \
inventing documentation?

Answer with exactly one value:
- "pass": all that apply hold.
- "fail": one is violated. Name it, quoting the unsupported part.
- "insufficient_evidence": the tool results shown are too incomplete to verify the answer.
"""


def grounded_judge(model: str) -> Judge:
    """Build the reference-free judge of production answers (lecture 4's rubric without expectations)."""
    return make_judge(
        name="grounded_answer",
        instructions=GROUNDED_INSTRUCTIONS,
        model=f"databricks:/{model}",
        feedback_value_type=Literal["pass", "fail", "insufficient_evidence"],
    )


def grounded_answer_scorer(model: str) -> Scorer:
    """Score a production trace with the grounded_answer judge, fed from the trace's own spans."""
    judge = grounded_judge(model)

    @scorer(name="grounded_answer")
    def grounded_answer(trace: Trace) -> Feedback:
        turn = turn_from_trace(trace)
        return judge(inputs={"question": turn.question}, outputs=turn.outputs())

    return grounded_answer


def _table(config: ProjectConfig, name: str) -> str:
    return f"`{config.catalog}`.`{config.schema}`.`{name}`"


def app_traces_cte(config: ProjectConfig, env: str) -> str:
    """Return the SQL of the environment's App traces: tag deployment=app and env=<env>, not deleted."""
    annotations = _table(config, "llmops_otel_annotations")
    return f"""
    app_traces AS (
        SELECT target_id AS trace_id
        FROM {annotations}
        WHERE target_type = 'TRACE' AND annotation_type = 'TAG' AND deleted_at IS NULL
          AND name IN ('deployment', 'env')
        GROUP BY target_id
        HAVING max(CASE WHEN name = 'deployment' THEN try_cast(value AS STRING) END) = 'app'
           AND max(CASE WHEN name = 'env' THEN try_cast(value AS STRING) END) = '{env}'
    )"""


def pending_traces_sql(config: ProjectConfig, env: str) -> str:
    """Return the SQL listing App traces that finished and have no production feedback yet, oldest first."""
    spans, annotations = _table(config, "llmops_otel_spans"), _table(config, "llmops_otel_annotations")
    return f"""
    WITH {app_traces_cte(config, env)}
    SELECT root.trace_id
    FROM {spans} root
    JOIN app_traces USING (trace_id)
    WHERE root.parent_span_id IS NULL
      AND NOT EXISTS (
          SELECT 1 FROM {annotations} feedback
          WHERE feedback.target_type = 'TRACE' AND feedback.target_id = root.trace_id
            AND feedback.annotation_type = 'FEEDBACK' AND feedback.name = '{PRODUCTION_SCORERS[0]}'
            AND feedback.deleted_at IS NULL
      )
    ORDER BY root.time ASC"""


def monitoring_view_sql(config: ProjectConfig, env: str) -> str:
    """Return the CREATE VIEW statement of the live monitoring view: one row per App request.

    The user appears only as a hash (distinct users can be counted, nobody identified); the estimated cost
    uses the token prices of project_config.yml, which are an assumption until checked against billing.
    """
    if config.token_prices is None:
        raise ValueError("token_prices is missing from project_config.yml")
    spans, annotations = _table(config, "llmops_otel_spans"), _table(config, "llmops_otel_annotations")
    prices = config.token_prices
    fallback = FALLBACK_ANSWER.replace("'", "\\'")
    # Feedback values are true/false (code checks) or pass/fail/insufficient_evidence (judge): 1, 0 or NULL
    scores = ",\n        ".join(
        f"max(CASE WHEN name = '{name}' THEN CASE WHEN raw_score IN ('true', 'pass', 'yes') THEN 1 "
        f"WHEN raw_score IN ('false', 'fail', 'no') THEN 0 END END) AS {name}"
        for name in PRODUCTION_SCORERS
    )
    return f"""
CREATE OR REPLACE VIEW {_table(config, VIEW_NAME)}
COMMENT 'One row per request to the Docs Curator App ({env}): latency, tools, tokens, estimated cost, errors and production scores. Created by lecture_6/6.3_create_monitoring_view.py.'
AS
WITH {app_traces_cte(config, env)},
tags AS (
    SELECT target_id AS trace_id,
        max(CASE WHEN name = 'git_sha' THEN try_cast(value AS STRING) END) AS git_sha,
        max(CASE WHEN name = 'package_version' THEN try_cast(value AS STRING) END) AS package_version
    FROM {annotations}
    WHERE target_type = 'TRACE' AND annotation_type = 'TAG' AND deleted_at IS NULL
    GROUP BY target_id
),
per_trace AS (
    SELECT s.trace_id,
        min(s.time) AS request_time,
        (max(s.end_time_unix_nano) - min(s.start_time_unix_nano)) / 1e9 AS latency_seconds,
        count(*) AS span_count,
        count_if(s.name = 'call_llm') AS llm_calls,
        count_if(s.name = 'tool:search_docs') AS search_calls,
        count_if(s.name LIKE 'tool:query_space_%') AS genie_calls,
        coalesce(sum(CASE WHEN s.name = 'call_llm' THEN try_cast(s.attributes:prompt_tokens AS BIGINT) END), 0)
            AS prompt_tokens,
        coalesce(sum(CASE WHEN s.name = 'call_llm' THEN try_cast(s.attributes:completion_tokens AS BIGINT) END), 0)
            AS completion_tokens,
        max(CASE WHEN s.status.code IN ('ERROR', 'STATUS_CODE_ERROR') THEN 1 ELSE 0 END) AS has_error,
        concat_ws(', ', collect_set(CASE WHEN s.status.code IN ('ERROR', 'STATUS_CODE_ERROR') THEN s.name END))
            AS error_spans,
        max(CASE WHEN s.name = '{CHAT_SPAN}' THEN try_variant_get(
            parse_json(s.attributes:['mlflow.spanInputs']::string), '$.session_id', 'string') END) AS session_id,
        max(CASE WHEN s.name = '{CHAT_SPAN}' THEN try_variant_get(
            parse_json(s.attributes:['mlflow.spanOutputs']::string), '$.answer', 'string') END) AS answer
    FROM {spans} s
    JOIN app_traces USING (trace_id)
    GROUP BY s.trace_id
),
latest_feedback AS (
    SELECT target_id AS trace_id, name, lower(try_cast(value AS STRING)) AS raw_score,
        row_number() OVER (PARTITION BY target_id, name ORDER BY created_at DESC) AS rn
    FROM {annotations}
    WHERE target_type = 'TRACE' AND annotation_type = 'FEEDBACK' AND deleted_at IS NULL
      AND name IN ({", ".join(f"'{name}'" for name in PRODUCTION_SCORERS)})
),
scores AS (
    SELECT trace_id,
        {scores},
        max(CASE WHEN name = 'grounded_answer' THEN trim(BOTH '"' FROM raw_score) END) AS grounded_verdict
    FROM latest_feedback WHERE rn = 1
    GROUP BY trace_id
)
SELECT p.trace_id, p.request_time, date_trunc('HOUR', p.request_time) AS request_hour,
    to_date(p.request_time) AS request_date,
    substr(sha2(split_part(p.session_id, '/', 1), 256), 1, 12) AS user_hash,
    split_part(p.session_id, '/', 2) AS conversation_id,
    t.git_sha, t.package_version,
    p.latency_seconds, p.span_count, p.llm_calls, p.search_calls, p.genie_calls,
    p.search_calls + p.genie_calls AS tool_calls,
    p.prompt_tokens, p.completion_tokens, p.prompt_tokens + p.completion_tokens AS total_tokens,
    (p.prompt_tokens * {prices.input_usd_per_million} + p.completion_tokens * {prices.output_usd_per_million}) / 1e6
        AS estimated_cost_usd,
    p.has_error, nullif(p.error_spans, '') AS error_spans,
    CASE WHEN trim(p.answer) = '{fallback}' THEN 1 ELSE 0 END AS is_fallback,
    -- No answer recorded: the request was cut off (App stopped, client gone) or its spans are still arriving
    CASE WHEN p.answer IS NULL THEN 0 ELSE 1 END AS is_complete,
    length(p.answer) AS answer_chars,
    s.cited_urls_retrieved, s.answered_with_source, s.grounded_answer, s.grounded_verdict
FROM per_trace p
LEFT JOIN tags t USING (trace_id)
LEFT JOIN scores s USING (trace_id)
"""
