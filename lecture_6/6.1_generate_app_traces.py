# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Send realistic traffic to the running App, so it records production traces."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Lecture 6.1: Generate App traces
# MAGIC
# MAGIC The App must be running (`databricks bundle run docs_agent_app -t <env>`). Each question goes through
# MAGIC `POST /responses` with an OAuth token for the App, like any client, and becomes one trace tagged
# MAGIC `deployment=app`. The set mixes what users ask: how-tos, a follow-up in the same conversation (memory),
# MAGIC a page-catalog question (Genie), a question the docs don't cover, and an out-of-scope request.
# MAGIC Each call costs model tokens.

# COMMAND ----------

from uuid import uuid4

from databricks.sdk import WorkspaceClient
from databricks.sdk.runtime import dbutils
from databricks.sdk.service.apps import ComputeState
from loguru import logger

from docs_curator.app_client import answer_text, app_token, ask
from docs_curator.config import load_config

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("request_count", "10")
env, request_count = dbutils.widgets.get("env"), int(dbutils.widgets.get("request_count"))
cfg = load_config("../project_config.yml", env=env)
w = WorkspaceClient()

# One conversation id per entry: questions sharing an id are a conversation (the second one is a follow-up)
TRAFFIC = [
    ("a", "How do I make the second task of a job depend on the first one in a bundle?"),
    ("a", "And how do I make it run only if the first one failed?"),
    ("b", "What happens to my jobs when I deploy a bundle target with mode: development?"),
    ("c", "Which bundles documentation pages were updated most recently?"),
    ("d", "How do I run a task once for each item in a list in a Lakeflow job?"),
    ("e", "Show me the bundle YAML to trigger a job when new files arrive in a volume."),
    ("f", "How do I define a variable with a different value per target and use it in a job?"),
    ("g", "How do I define a Delta Sharing share as a resource in a bundle?"),
    ("h", "Write me a Python function that reverses a linked list."),
    ("i", "How do I make a bundle job run as a service principal?"),
]
if not 1 <= request_count <= len(TRAFFIC):
    raise ValueError(f"request_count must be between 1 and {len(TRAFFIC)}")

# COMMAND ----------

app = w.apps.get(name=cfg.app_name)
if not app.url or app.compute_status.state != ComputeState.ACTIVE:
    raise RuntimeError(
        f"Start the App first: databricks bundle run docs_agent_app -t {env} ({app.compute_status.state})"
    )
token = app_token(w, app)
conversations = {key: f"monitoring-{uuid4()}" for key, _ in TRAFFIC}

for index, (key, question) in enumerate(TRAFFIC[:request_count], start=1):
    status, body = ask(app, token, question, conversation_id=conversations[key], request_id=f"monitoring-{uuid4()}")
    trace_id = body.get("custom_outputs", {}).get("trace_id", "-")
    logger.info(
        f"[{index}/{request_count}] HTTP {status}, {len(answer_text(body))} chars, trace {trace_id}: {question}"
    )
