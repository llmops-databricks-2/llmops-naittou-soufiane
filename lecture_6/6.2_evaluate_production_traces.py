# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Score the App's traces after the fact: code checks on every trace, the judge on a stable sample."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Lecture 6.2: Evaluate production traces
# MAGIC
# MAGIC Production has no reviewed expectations, so the scorers read each trace itself: the question and answer
# MAGIC from the `docs_curator.chat` span, the documentation from the `tool:*` spans (`docs_curator.monitoring`).
# MAGIC
# MAGIC | Scorer | On | Passes when |
# MAGIC |---|---|---|
# MAGIC | `cited_urls_retrieved` | every trace | every link of the answer was returned by a tool |
# MAGIC | `answered_with_source` | every trace | not the fallback answer; links a page when a tool was called |
# MAGIC | `grounded_answer` (judge) | `judge_sample_rate` of the traces | claims and YAML supported by the tool results |
# MAGIC
# MAGIC Only traces without feedback are scored, so a rerun picks up new traffic. MLflow writes the feedback onto
# MAGIC the original traces; the monitoring view reads it from there.

# COMMAND ----------

import mlflow
from databricks.sdk.runtime import dbutils
from loguru import logger
from pyspark.sql import SparkSession

from docs_curator.config import load_config
from docs_curator.monitoring import (
    grounded_answer_scorer,
    in_judge_sample,
    pending_traces_sql,
    production_answered_with_source,
    production_cited_urls,
)
from docs_curator.tracing import configure_tracing

spark = SparkSession.builder.getOrCreate()
dbutils.widgets.text("env", "dev")
env = dbutils.widgets.get("env")
cfg = load_config("../project_config.yml", env=env)
configure_tracing(cfg)

# COMMAND ----------

pending = [row.trace_id for row in spark.sql(pending_traces_sql(cfg, env)).collect()]
logger.info(f"{len(pending)} App traces of {env} without production feedback")
traces = [mlflow.get_trace(trace_id) for trace_id in pending]
traces = [
    trace for trace in traces if trace is not None and any(s.name == "docs_curator.chat" for s in trace.data.spans)
]
sample = [trace for trace in traces if in_judge_sample(trace.info.trace_id, cfg.judge_sample_rate)]
logger.info(f"{len(traces)} to score; {len(sample)} in the judge sample (rate {cfg.judge_sample_rate})")

# COMMAND ----------

if traces:
    # The judge first, on its sample; then the code checks on all, which also mark the traces as evaluated
    if sample:
        judged = mlflow.genai.evaluate(data=sample, scorers=[grounded_answer_scorer(cfg.llm_endpoint)])
        logger.info(f"Judge: {judged.metrics}")
    checked = mlflow.genai.evaluate(data=traces, scorers=[production_cited_urls, production_answered_with_source])
    logger.info(f"Code checks: {checked.metrics}")
else:
    logger.info("Nothing to score: generate traffic with 6.1 first")
