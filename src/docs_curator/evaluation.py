"""Evaluation of the Docs Curator agent: reviewed cases, code checks and a domain judge.

evaluation/cases/{dev,holdout}.yaml (reviewed cases: question, prior turns, expected behavior)
   ↓ load_cases → mlflow.genai.evaluate rows: inputs + expectations
   ↓ predict_fn: agent.chat(question, history=prior_turns), traced
outputs: answer, tools called, tool results
   ↓ code checks: cited_urls_retrieved, answered_with_source, tool_use_matches
   ↓ judge: docs_answer_judge → pass | fail | insufficient_evidence, with a rationale
evaluation run in the environment's experiment
"""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import yaml
from mlflow.entities import Feedback
from mlflow.genai.judges import make_judge
from mlflow.genai.judges.base import Judge
from mlflow.genai.scorers import scorer
from mlflow.models import EvaluationResult

from docs_curator.agent import FALLBACK_ANSWER, DocsCuratorAgent

ExpectedTool = Literal["search_docs", "genie", "none"]
# Genie's managed MCP tools are named after the space: query_space_<id>, poll_response_<id>
GENIE_TOOL_PREFIXES = ("query_space_", "poll_response_")
# A link in an answer or a tool result; stops at Markdown and JSON delimiters
LINK = re.compile(r"https?://[^\s)\]\"'>,]+")
# Fenced code blocks: links in YAML examples are placeholders (workspace hosts), not citations
CODE_BLOCK = re.compile(r"```.*?(```|$)", re.DOTALL)


def load_cases(cases_dir: str | Path, split: Literal["dev", "holdout"]) -> list[dict[str, Any]]:
    """Load one split's reviewed cases as mlflow.genai.evaluate rows (inputs, expectations).

    MLflow stores each expectation as an assessment and rejects null values: an unset field (expect_sources:
    null, "not checked") is left out, and the scorers read it as missing.
    """
    cases = yaml.safe_load(Path(cases_dir, f"{split}.yaml").read_text())
    rows = []
    for case in cases:
        expectations = {
            "case_id": case["id"],
            "category": case["category"],
            "expected_tool": case["expected_tool"],
            "expect_sources": case.get("expect_sources"),
            "expected_urls": case.get("expected_urls") or [],
            "expected_behavior": case["expected_behavior"],
        }
        rows.append(
            {
                "inputs": {"question": case["question"], "prior_turns": case.get("prior_turns") or []},
                "expectations": {key: value for key, value in expectations.items() if value is not None},
            }
        )
    return rows


def make_predict_fn(agent: DocsCuratorAgent) -> Callable[..., dict[str, Any]]:
    """Wrap the agent for evaluation: one traced chat per case, its earlier turns replayed, no memory."""

    def predict_fn(question: str, prior_turns: list[dict[str, str]]) -> dict[str, Any]:
        turn = agent.chat(question, history=prior_turns)
        return {
            "answer": turn.answer,
            "tools_called": [call["function"]["name"] for call in turn.tool_calls],
            "tool_results": [message["content"] for message in turn.messages if message["role"] == "tool"],
        }

    return predict_fn


def normalize_url(url: str) -> str:
    """Compare URLs without trailing slash, fragment or trailing punctuation."""
    return url.split("#")[0].rstrip("/.;:")


def links(text: str) -> set[str]:
    """Return the distinct links of a text, normalized."""
    return {normalize_url(url) for url in LINK.findall(text)}


@scorer
def cited_urls_retrieved(outputs: dict[str, Any]) -> Feedback:
    """Every link in the answer's prose was returned by a tool in this turn: no invented or remembered pages.

    Links inside code blocks are left out: they are example values such as a workspace host, not citations.
    """
    cited = links(CODE_BLOCK.sub("", outputs["answer"]))
    retrieved = (
        set().union(*(links(result) for result in outputs["tool_results"])) if outputs["tool_results"] else set()
    )
    invented = sorted(cited - retrieved)
    if invented:
        return Feedback(value=False, rationale=f"Links no tool returned: {invented}")
    return Feedback(value=True, rationale=f"{len(cited)} link(s), all from tool results")


@scorer
def answered_with_source(outputs: dict[str, Any], expectations: dict[str, Any]) -> Feedback | None:
    """Check that a case needing sources gets a real answer with a link; skip it when expect_sources is unset."""
    expect_sources = expectations.get("expect_sources")
    if expect_sources is None:
        return None
    answer = outputs["answer"]
    if answer.strip() == FALLBACK_ANSWER:
        return Feedback(value=False, rationale="The turn ended with the fallback answer")
    has_link = bool(links(answer))
    if expect_sources and not has_link:
        return Feedback(value=False, rationale="No link in an answer that needs sources")
    return Feedback(value=True, rationale="Has a source link" if has_link else "No source needed")


def tool_kind(name: str) -> str:
    """Group the tool names into the kinds the cases expect."""
    return "genie" if name.startswith(GENIE_TOOL_PREFIXES) else name


@scorer
def tool_use_matches(outputs: dict[str, Any], expectations: dict[str, Any]) -> Feedback:
    """Check that the expected tool was called; for greetings and out-of-scope questions, no tool at all."""
    expected = expectations["expected_tool"]
    called = [tool_kind(name) for name in outputs["tools_called"]]
    ok = not called if expected == "none" else expected in called
    return Feedback(value=ok, rationale=f"expected {expected}, called {called or 'no tool'}")


JUDGE_INSTRUCTIONS = """\
You review answers of the Databricks Docs Curator, an assistant that answers questions about Declarative \
Automation Bundles and Lakeflow Jobs only from the documentation its tools return.

The request (question and earlier turns of the conversation): {{ inputs }}

The agent's output (answer, tools called, and the full tool results it had): {{ outputs }}

The reviewed expectations for this case (expected behavior, pages a good answer would cite): {{ expectations }}

Decide, using only the tool results as evidence of what the documentation says:
1. Does the answer do what expected_behavior describes, including what it must not do?
2. Is every factual claim, configuration key and YAML line in the answer supported by the tool results? A \
YAML key or setting that appears in no tool result is unsupported, even if it exists in reality.
3. When the tool results don't contain the answer, does the answer say so instead of guessing?
4. Are the cited pages ones the tool results returned?

Answer with exactly one value:
- "pass": all four hold.
- "fail": any of them is violated. Name the first violation.
- "insufficient_evidence": the output doesn't contain enough of the tool results to verify the answer's \
claims (for example they are missing or cut off), so you cannot decide. Don't use it because the \
documentation lacks the answer: that case is judged by point 3.

Give a short rationale quoting the unsupported or missing part."""


def docs_answer_judge(model: str) -> Judge:
    """Build the domain judge: does the answer follow the expected behavior, grounded in the tool results."""
    return make_judge(
        name="docs_answer_judge",
        instructions=JUDGE_INSTRUCTIONS,
        model=f"databricks:/{model}",
        feedback_value_type=Literal["pass", "fail", "insufficient_evidence"],
    )


def scorers(judge_model: str) -> list[Any]:
    """Return the code checks and the judge, in report order."""
    return [cited_urls_retrieved, answered_with_source, tool_use_matches, docs_answer_judge(judge_model)]


def results_table(result: EvaluationResult) -> list[dict[str, Any]]:
    """One row per case: id, answer, and each assessment's value and rationale, for reading before metrics."""
    rows = []
    for _, row in result.tables["eval_results"].iterrows():
        expectations = row.get("expectations") or {}
        outputs = row.get("outputs") or {}
        record = {"case_id": expectations.get("case_id"), "answer": outputs.get("answer")}
        for assessment in row.get("assessments") or []:
            name = assessment.get("assessment_name") or assessment.get("name")
            feedback = assessment.get("feedback") or {}
            record[name] = feedback.get("value", assessment.get("value"))
            record[f"{name}_rationale"] = assessment.get("rationale")
        rows.append(record)
    return rows


def judge_verdicts(experiment_id: str, run_id: str, judge: str = "docs_answer_judge") -> dict[str, str]:
    """Read the judge's verdict per case id in one evaluation run from the run's traces."""
    import mlflow  # noqa: PLC0415 - only needed when reading a workspace run

    verdicts = {}
    for trace in mlflow.search_traces(locations=[experiment_id], run_id=run_id, return_type="list"):
        assessments = {assessment.name: assessment.value for assessment in trace.info.assessments}
        if "case_id" in assessments and judge in assessments:
            verdicts[assessments["case_id"]] = assessments[judge]
    return verdicts


def judge_agreement(judge_values: dict[str, str], human_labels: dict[str, str]) -> dict[str, Any]:
    """Compare the judge's verdicts with human labels on the cases both labelled."""
    shared = sorted(set(judge_values) & set(human_labels))
    disagreements = [
        {"case_id": case, "judge": judge_values[case], "human": human_labels[case]}
        for case in shared
        if judge_values[case] != human_labels[case]
    ]
    return {
        "cases": len(shared),
        "agreement": (len(shared) - len(disagreements)) / len(shared) if shared else None,
        "disagreements": disagreements,
    }


def dump_rows(rows: list[dict[str, Any]], path: str | Path) -> None:
    """Write result rows as JSON lines (review files, evidence)."""
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in rows))


CODE_CHECKS = ("cited_urls_retrieved", "answered_with_source", "tool_use_matches")


def release_gate_failures(rows: list[dict[str, Any]], code_checks_min: float, judge_pass_min: float) -> list[str]:
    """Return why an evaluation doesn't allow a release; empty when it does.

    Each code check needs code_checks_min of the cases it applies to (a skipped case doesn't count), and the
    judge must pass judge_pass_min of all cases.
    """
    if not rows:
        return ["no evaluation results"]
    failures = []
    for check in CODE_CHECKS:
        values = [row.get(check) for row in rows if row.get(check) is not None]
        rate = sum(value is True for value in values) / len(values) if values else 1.0
        if rate < code_checks_min:
            failures.append(f"{check}: {rate:.0%} of {len(values)} cases, needs {code_checks_min:.0%}")
    verdicts = [row.get("docs_answer_judge") for row in rows]
    judge_rate = verdicts.count("pass") / len(verdicts)
    if judge_rate < judge_pass_min:
        failures.append(f"docs_answer_judge: {judge_rate:.0%} pass, needs {judge_pass_min:.0%}")
    return failures
