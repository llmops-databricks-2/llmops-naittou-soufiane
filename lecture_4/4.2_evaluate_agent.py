# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Evaluate the agent on the reviewed cases: code checks, a domain judge, and the judge checked by people."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Lecture 4.2: Evaluating the agent
# MAGIC
# MAGIC ```text
# MAGIC evaluation/cases/<split>.yaml → agent.chat(question, history=prior_turns), traced
# MAGIC    → code checks: cited_urls_retrieved, answered_with_source, tool_use_matches
# MAGIC    → judge: docs_answer_judge (pass | fail | insufficient_evidence, with a rationale)
# MAGIC    → evaluation run in the experiment, with the agent's version, prompt, cases and judge recorded
# MAGIC ```
# MAGIC
# MAGIC Run the `dev` split while changing the agent. The `holdout` split is only run to assess a finished change.

# COMMAND ----------

import hashlib
import os
from collections import Counter
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from databricks.sdk import WorkspaceClient
from databricks.sdk.runtime import dbutils
from loguru import logger

from docs_curator.agent import DocsCuratorAgent
from docs_curator.config import load_config
from docs_curator.evaluation import (
    judge_agreement,
    judge_verdicts,
    load_cases,
    make_predict_fn,
    results_table,
    scorers,
)
from docs_curator.tracing import configure_tracing, version_tags

dbutils.widgets.text("env", "dev")
dbutils.widgets.dropdown("split", "dev", ["dev", "holdout"])
# What this run tests, when the code isn't committed yet (for example "baseline" against a change)
dbutils.widgets.text("label", "")
env, split, label = dbutils.widgets.get("env"), dbutils.widgets.get("split"), dbutils.widgets.get("label")
cfg = load_config("../project_config.yml", env=env)
w = WorkspaceClient()

# Few cases at a time: the agent and the judge share the AI Gateway's rate limits
os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = "2"
JUDGE_MODEL = cfg.llm_endpoint
CASES_DIR = Path("../evaluation/cases")

# COMMAND ----------

experiment = configure_tracing(cfg)
tags = version_tags(env, cfg.llm_endpoint, cfg.genie_space_id, deployment="evaluation")
agent = DocsCuratorAgent.from_config(cfg, w, trace_tags=tags)
data = load_cases(CASES_DIR, split)
logger.info(f"{len(data)} {split} cases, agent {tags['git_sha']} ({tags['package_version']}), judge {JUDGE_MODEL}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Run the evaluation
# MAGIC
# MAGIC The run records what is needed to compare runs: agent version and configuration, the prompt (hash and
# MAGIC text), the cases file, and the judge model.

# COMMAND ----------

cases_text = (CASES_DIR / f"{split}.yaml").read_text()
run_name = "-".join(part for part in ("eval", split, tags["git_sha"], label) if part)
with mlflow.start_run(run_name=run_name) as run:
    mlflow.log_params(
        {
            **tags,
            "split": split,
            "label": label,
            "cases": len(data),
            "cases_sha256": hashlib.sha256(cases_text.encode()).hexdigest()[:12],
            "system_prompt_sha256": hashlib.sha256(cfg.system_prompt.encode()).hexdigest()[:12],
            "judge_model": JUDGE_MODEL,
            "max_iterations": agent.max_iterations,
        }
    )
    mlflow.log_text(cfg.system_prompt, "system_prompt.txt")
    mlflow.log_text(cases_text, f"cases/{split}.yaml")
    result = mlflow.genai.evaluate(data=data, predict_fn=make_predict_fn(agent), scorers=scorers(JUDGE_MODEL))

logger.info(f"Run {run.info.run_id}: {result.metrics}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Read every case before the metrics
# MAGIC
# MAGIC One row per case: the answer, each check's value and the judge's verdict with its rationale.

# COMMAND ----------

rows = pd.DataFrame(results_table(result)).sort_values("case_id")
display(rows)  # noqa: F821
logger.info(f"Judge verdicts: {Counter(rows['docs_answer_judge'])}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Where a superficial check passes and the judge doesn't
# MAGIC
# MAGIC `answered_with_source` only asks for a link. An answer can link a real page and still contain YAML the
# MAGIC page doesn't show: the judge, comparing with the tool results, catches it.

# COMMAND ----------

superficial = rows[(rows["answered_with_source"] == True) & (rows["docs_answer_judge"] != "pass")]  # noqa: E712
display(superficial[["case_id", "answer", "docs_answer_judge", "docs_answer_judge_rationale"]])  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. The judge against human decisions
# MAGIC
# MAGIC `evaluation/human_review.yaml` holds our own verdict per case for one run, written after reading its
# MAGIC answers and traces. Answers change between runs, so it is compared with the judge's verdicts of that same
# MAGIC run. Disagreements show where the judge's instructions, or our expectations, are unclear.

# COMMAND ----------

review = yaml.safe_load(Path("../evaluation/human_review.yaml").read_text())
human = {entry["case_id"]: entry["verdict"] for entry in review["cases"]}
report = judge_agreement(judge_verdicts(experiment.experiment_id, review["run_id"]), human)
logger.info(f"Judge vs human on run {review['run_id']}, {report['cases']} cases: agreement {report['agreement']}")
display(pd.DataFrame(report["disagreements"]))  # noqa: F821
