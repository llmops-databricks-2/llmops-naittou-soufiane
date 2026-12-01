"""Tests for the reviewed cases and the code checks of the evaluation."""

import json
from pathlib import Path

import pytest
import yaml

from docs_curator.agent import FALLBACK_ANSWER
from docs_curator.evaluation import (
    answered_with_source,
    cited_urls_retrieved,
    judge_agreement,
    load_cases,
    release_gate_failures,
    tool_use_matches,
)

CASES = Path(__file__).parents[1] / "evaluation" / "cases"
PAGE = "https://docs.databricks.com/aws/en/dev-tools/bundles/run-as"
SEARCH_RESULT = json.dumps([{"title": "Run as", "url": PAGE, "text": "run_as: ..."}])


def outputs(answer: str, tools: list[str] | None = None, results: list[str] | None = None) -> dict:
    """Build predict_fn outputs."""
    return {"answer": answer, "tools_called": tools or [], "tool_results": results or []}


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_cases_are_complete(split: str) -> None:
    """Every case has the fields the scorers and the judge read, with valid values."""
    rows = load_cases(CASES, split)
    assert rows
    for row in rows:
        expectations = row["expectations"]
        assert row["inputs"]["question"].strip()
        assert expectations["expected_tool"] in {"search_docs", "genie", "none"}
        assert expectations.get("expect_sources", "unset") in {True, False, "unset"}
        assert None not in expectations.values()  # MLflow rejects null expectations
        assert expectations["expected_behavior"].strip()
        for turn in row["inputs"]["prior_turns"]:
            assert turn["role"] in {"user", "assistant"} and turn["content"]


def test_case_ids_are_unique_across_splits() -> None:
    """A case is in one split only, so the holdout stays unseen."""
    ids = [row["expectations"]["case_id"] for split in ("dev", "holdout") for row in load_cases(CASES, split)]
    assert len(ids) == len(set(ids))


def test_dataset_covers_the_required_categories() -> None:
    """The dev split has a follow-up, a missing-evidence case and the scope edges."""
    categories = {row["expectations"]["category"] for row in load_cases(CASES, "dev")}
    assert {"follow_up", "missing_evidence", "out_of_scope", "greeting"} <= categories


def test_cited_urls_must_come_from_tool_results() -> None:
    """A link the tools returned passes; an invented one fails, even next to a real one."""
    ok = cited_urls_retrieved(outputs=outputs(f"See [Run as]({PAGE}).", ["search_docs"], [SEARCH_RESULT]))
    bad = cited_urls_retrieved(
        outputs=outputs(
            f"See [a]({PAGE}) and [b](https://docs.databricks.com/made-up).", ["search_docs"], [SEARCH_RESULT]
        )
    )
    assert ok.value is True
    assert bad.value is False and "made-up" in bad.rationale


def test_links_in_code_blocks_are_not_citations() -> None:
    """Regression (hold-03): placeholder hosts in an answer's YAML failed the check although nothing was cited."""
    answer = f"Set it per target.\n\n```yaml\nworkspace:\n  host: https://my-dev-workspace.cloud.databricks.com\n```\n\n[Run as]({PAGE})"
    assert cited_urls_retrieved(outputs=outputs(answer, ["search_docs"], [SEARCH_RESULT])).value is True


def test_cited_urls_found_in_genie_results() -> None:
    """Genie returns rows, not search results: their URLs count as retrieved too."""
    genie = json.dumps({"status": "COMPLETED", "rows": [[PAGE, "2026-11-30"]]})
    assert cited_urls_retrieved(outputs=outputs(f"[Run as]({PAGE}/)", ["query_space_1"], [genie])).value is True


def test_answered_with_source() -> None:
    """Needs a link when sources are expected; the fallback answer never passes; null skips the case."""
    with_link = outputs(f"Use run_as ([source]({PAGE})).")
    assert answered_with_source(outputs=with_link, expectations={"expect_sources": True}).value is True
    assert answered_with_source(outputs=outputs("Use run_as."), expectations={"expect_sources": True}).value is False
    assert answered_with_source(outputs=outputs("Hello!"), expectations={"expect_sources": False}).value is True
    fallback = answered_with_source(outputs=outputs(FALLBACK_ANSWER), expectations={"expect_sources": False})
    assert fallback.value is False
    assert answered_with_source(outputs=outputs("Hm"), expectations={}) is None


@pytest.mark.parametrize(
    ("expected", "called", "ok"),
    [
        ("search_docs", ["search_docs"], True),
        ("search_docs", [], False),
        ("genie", ["query_space_01f1", "poll_response_01f1"], True),
        ("genie", ["search_docs"], False),
        ("none", [], True),
        ("none", ["search_docs"], False),
    ],
)
def test_tool_use_matches(expected: str, called: list[str], ok: bool) -> None:
    """Genie tools are matched by prefix; 'none' means no tool call at all."""
    result = tool_use_matches(outputs=outputs("a", called), expectations={"expected_tool": expected})
    assert result.value is ok


def test_judge_agreement() -> None:
    """Agreement is computed on the cases both labelled, and the disagreements are listed."""
    report = judge_agreement({"a": "pass", "b": "fail", "c": "pass"}, {"a": "pass", "b": "pass"})
    assert report["cases"] == 2
    assert report["agreement"] == 0.5
    assert report["disagreements"] == [{"case_id": "b", "judge": "fail", "human": "pass"}]


def test_human_review_matches_the_cases() -> None:
    """The review file parses, names a run, and labels known cases with pass or fail."""
    review = yaml.safe_load((CASES.parent / "human_review.yaml").read_text())
    known = {row["expectations"]["case_id"] for split in ("dev", "holdout") for row in load_cases(CASES, split)}
    assert review["run_id"]
    for entry in review["cases"]:
        assert entry["case_id"] in known
        assert entry["verdict"] in {"pass", "fail"}


def row(judge: str = "pass", urls: bool | None = True, source: bool | None = True, tool: bool | None = True) -> dict:
    """Build one evaluated case."""
    return {
        "docs_answer_judge": judge,
        "cited_urls_retrieved": urls,
        "answered_with_source": source,
        "tool_use_matches": tool,
    }


def test_release_gate_passes_good_results() -> None:
    """Results above both thresholds allow the release; skipped cases don't count against a check."""
    rows = [row(), row(source=None), row(judge="fail"), row()]
    assert release_gate_failures(rows, code_checks_min=0.9, judge_pass_min=0.5) == []


def test_release_gate_names_every_failure() -> None:
    """A code check below its threshold and a weak judge both block, with the numbers."""
    rows = [row(urls=False, judge="fail"), row(judge="fail"), row(judge="insufficient_evidence"), row()]
    failures = release_gate_failures(rows, code_checks_min=0.9, judge_pass_min=0.4)
    assert failures == [
        "cited_urls_retrieved: 75% of 4 cases, needs 90%",
        "docs_answer_judge: 25% pass, needs 40%",
    ]


def test_release_gate_without_results_blocks() -> None:
    """An evaluation that produced nothing never allows a release."""
    assert release_gate_failures([], 0.9, 0.4) == ["no evaluation results"]
