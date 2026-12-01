# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Trace the agent: where traces go, what one request records, and how to find it again."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Lecture 4.1: Tracing the agent
# MAGIC
# MAGIC Every `agent.chat` call is one MLflow trace in the environment's experiment, stored in Unity Catalog
# MAGIC tables of our schema. The trace carries the session id, a request id and the version of the code and
# MAGIC configuration, and has one span per step:
# MAGIC
# MAGIC ```text
# MAGIC docs_curator.chat   AGENT   session, client request id, tags: git_sha, package_version, env, llm_endpoint, ...
# MAGIC ├─ memory_load      MEMORY  messages replayed (ERROR if Lakebase fails)
# MAGIC ├─ call_llm         LLM     messages in, assistant message out, finish reason, tokens
# MAGIC ├─ tool:<name>      TOOL    arguments, full result (ERROR if the tool fails)
# MAGIC ├─ add_sources      PARSER  answer before and after its sources
# MAGIC └─ memory_save      MEMORY  messages saved (ERROR if Lakebase fails)
# MAGIC ```

# COMMAND ----------

from uuid import uuid4

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.runtime import dbutils
from loguru import logger
from pyspark.sql import SparkSession

from docs_curator.agent import DocsCuratorAgent
from docs_curator.config import load_config
from docs_curator.tracing import configure_tracing, span_tree, version_tags

spark = SparkSession.builder.getOrCreate()
w = WorkspaceClient()

dbutils.widgets.text("env", "dev")
env = dbutils.widgets.get("env")
cfg = load_config("../project_config.yml", env=env)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. The trace destination
# MAGIC
# MAGIC The experiment (`experiment_path`) is bound to Unity Catalog tables `llmops_otel_*` in our schema.
# MAGIC `configure_tracing` makes it active and stops if its traces would go anywhere else: the traces hold
# MAGIC questions, retrieved documentation and answers, and who reads them is decided by UC privileges.

# COMMAND ----------

experiment = configure_tracing(cfg)
logger.info(f"Experiment {experiment.name} ({experiment.experiment_id}) → {experiment.trace_location}")

tags = version_tags(env, cfg.llm_endpoint, cfg.genie_space_id, deployment="notebook")
logger.info(f"Version tags on every trace: {tags}")
agent = DocsCuratorAgent.from_config(cfg, w, trace_tags=tags)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. A successful request
# MAGIC
# MAGIC A content question in a new session: memory is loaded (empty), the model searches the docs, answers,
# MAGIC and the turn is saved.

# COMMAND ----------

session_id = f"lecture-4-1-{uuid4()}"
turn = agent.chat("How do I make the second task of a job depend on the first one in a bundle?", session_id=session_id)
logger.info(turn.answer)

trace = mlflow.get_trace(mlflow.get_last_active_trace_id(), flush=True)
logger.info(f"Trace {trace.info.trace_id} ({trace.info.state}), request {trace.info.client_request_id}")
logger.info("\n" + span_tree(trace))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. A follow-up in the same session
# MAGIC
# MAGIC `memory_load` now replays the first turn, so "it" can be resolved. Both traces share the session id.

# COMMAND ----------

turn = agent.chat("And how do I make it run only if the first one failed?", session_id=session_id)
logger.info(turn.answer)
trace = mlflow.get_trace(mlflow.get_last_active_trace_id(), flush=True)
memory_load = next(span for span in trace.data.spans if span.name == "memory_load")
logger.info(f"memory_load replayed {memory_load.outputs}")
logger.info("\n" + span_tree(trace))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. An edge case: thin evidence
# MAGIC
# MAGIC The docs show the `trigger.file_arrival` key, but none of its own settings. The tool span shows exactly
# MAGIC what the model had; anything in the answer's YAML beyond it was not in the documentation.

# COMMAND ----------

turn = agent.chat("Show me the bundle YAML to trigger a job when new files arrive in a volume.")
logger.info(turn.answer)
trace = mlflow.get_trace(mlflow.get_last_active_trace_id(), flush=True)
logger.info("\n" + span_tree(trace))
for span in trace.data.spans:
    if span.span_type == "TOOL":
        logger.info(f"{span.name} {span.inputs} → {str(span.outputs)[:1500]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Finding traces again
# MAGIC
# MAGIC By session through MLflow, and with SQL on the trace view in Unity Catalog.

# COMMAND ----------

session_traces = mlflow.search_traces(
    locations=[experiment.experiment_id],
    filter_string=f"request_metadata.`mlflow.trace.session` = '{session_id}'",
    order_by=["timestamp_ms ASC"],
)
logger.info(f"{len(session_traces)} traces in session {session_id}")
display(session_traces[["trace_id", "client_request_id", "state", "execution_duration"]])  # noqa: F821

# COMMAND ----------

display(  # noqa: F821
    spark.sql(
        f"""
        SELECT trace_id, client_request_id, state, request_time, execution_duration_ms
        FROM {cfg.catalog}.{cfg.schema}.llmops_trace_unified
        WHERE request_time > current_timestamp() - INTERVAL 1 HOUR
        ORDER BY request_time DESC
        """
    )
)
