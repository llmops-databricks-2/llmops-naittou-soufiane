# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Release gate: evaluate the agent of this environment and stop the release below the thresholds."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Lecture 5.2: Evaluation gate
# MAGIC
# MAGIC The reviewed cases (dev and holdout) run against this environment's data and agent. The release continues
# MAGIC only if each code check passes `release_gate.code_checks_min` of its cases and the judge passes
# MAGIC `release_gate.judge_pass_min` (project_config.yml). One run moves the judge by about 15 points (lecture 4):
# MAGIC the judge threshold catches a broken release, not a small regression.

# COMMAND ----------

import hashlib
import os
from pathlib import Path

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.runtime import dbutils
from loguru import logger

from docs_curator.agent import DocsCuratorAgent
from docs_curator.config import load_config
from docs_curator.evaluation import load_cases, make_predict_fn, release_gate_failures, results_table, scorers
from docs_curator.genie import find_genie_space
from docs_curator.tracing import configure_tracing, version_tags

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("git_sha", "")
env = dbutils.widgets.get("env")
if git_sha := dbutils.widgets.get("git_sha"):
    os.environ["GIT_SHA"] = git_sha
cfg = load_config("../project_config.yml", env=env)
os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = "2"  # the agent and the judge share the gateway's rate limits
CASES_DIR = Path("../evaluation/cases")

# COMMAND ----------

w = WorkspaceClient()
experiment = configure_tracing(cfg)
cfg.genie_space_id = cfg.genie_space_id or find_genie_space(w, cfg)
tags = version_tags(env, cfg.llm_endpoint, cfg.genie_space_id, deployment="release-gate")
agent = DocsCuratorAgent.from_config(cfg, w, trace_tags=tags)
data = load_cases(CASES_DIR, "dev") + load_cases(CASES_DIR, "holdout")

with mlflow.start_run(run_name=f"release-gate-{env}-{tags['git_sha']}"):
    mlflow.log_params(
        {
            **tags,
            "cases": len(data),
            "system_prompt_sha256": hashlib.sha256(cfg.system_prompt.encode()).hexdigest()[:12],
            "judge_model": cfg.llm_endpoint,
            "code_checks_min": cfg.release_gate.code_checks_min,
            "judge_pass_min": cfg.release_gate.judge_pass_min,
        }
    )
    result = mlflow.genai.evaluate(data=data, predict_fn=make_predict_fn(agent), scorers=scorers(cfg.llm_endpoint))
    rows = results_table(result)
    failures = release_gate_failures(rows, cfg.release_gate.code_checks_min, cfg.release_gate.judge_pass_min)
    verdicts = [row.get("docs_answer_judge") for row in rows]
    mlflow.log_metrics(
        {
            "release_gate_passed": float(not failures),
            "judge_pass_rate": verdicts.count("pass") / len(verdicts) if verdicts else 0.0,
        }
    )

for row in sorted(rows, key=lambda r: r["case_id"] or ""):
    logger.info(
        f"{row['case_id']}: judge={row.get('docs_answer_judge')} urls={row.get('cited_urls_retrieved')} "
        f"source={row.get('answered_with_source')} tool={row.get('tool_use_matches')}"
    )
if failures:
    raise RuntimeError("Release gate failed: " + "; ".join(failures))
logger.info(f"Release gate passed on {len(rows)} cases")
