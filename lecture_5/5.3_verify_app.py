# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Call the deployed App as its caller would, check the answer and its trace, then stop the App."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Lecture 5.3: Verify the App
# MAGIC
# MAGIC The App was started and deployed by `databricks bundle run docs_agent_app`. Here the job's identity calls it
# MAGIC with an OAuth token for the App (a token exchange: Apps don't accept the notebook token itself), through
# MAGIC both doors: the Responses API (`/responses`) and the chat UI's controller (`/api/chat`). Each answer must
# MAGIC be HTTP 200, not the fallback answer, with a documentation link, and its trace must be in Unity Catalog with
# MAGIC this release's tags. The App is stopped at the end (course cost control; production would keep it running).

# COMMAND ----------

import time
from uuid import uuid4

import mlflow
import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.runtime import dbutils
from databricks.sdk.service.apps import ComputeState
from loguru import logger

from docs_curator.agent import FALLBACK_ANSWER
from docs_curator.config import load_config
from docs_curator.tracing import configure_tracing

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("app_name", "")
dbutils.widgets.text("git_sha", "")
dbutils.widgets.dropdown("stop_app", "true", ["true", "false"])
env, app_name = dbutils.widgets.get("env"), dbutils.widgets.get("app_name")
cfg = load_config("../project_config.yml", env=env)
w = WorkspaceClient()
QUESTION = "How do I make the second task of a job depend on the first one in a bundle?"

# COMMAND ----------


def app_token(app_client_id: str) -> str:
    """Exchange this job's token for an OAuth token scoped to the App; never printed."""
    notebook_token = w.config.authenticate()["Authorization"].removeprefix("Bearer ")
    response = requests.post(
        f"{w.config.host}/oidc/v1/token",
        data={
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "subject_token": notebook_token,
            "subject_token_type": "urn:databricks:params:oauth:token-type:personal-access-token",
            "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
            "scope": "all-apis",
            "audience": app_client_id,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def check_answer(door: str, status: int, answer: str) -> None:
    """Fail the release on a non-200, the fallback answer, or an answer without a documentation link."""
    logger.info(f"{door}: HTTP {status}, {len(answer)} characters")
    if status != 200:
        raise RuntimeError(f"{door}: expected HTTP 200, got {status}")
    if answer.strip() == FALLBACK_ANSWER or "https://docs.databricks.com" not in answer:
        raise RuntimeError(f"{door}: no documented answer: {answer[:300]}")


def find_trace(trace_id: str, attempts: int = 12) -> mlflow.entities.Trace:
    """Wait for the App's trace to reach Unity Catalog (the App exports traces asynchronously)."""
    for _ in range(attempts):
        try:
            if trace := mlflow.get_trace(trace_id):
                return trace
        except Exception as error:  # noqa: BLE001 - not exported yet
            logger.info(f"Trace not there yet: {error!r}")
        time.sleep(10)
    raise RuntimeError(f"Trace {trace_id} not found in {cfg.catalog}.{cfg.schema}")


# COMMAND ----------

app = w.apps.get(name=app_name)
logger.info(f"App {app.name}: {app.url}, compute {app.compute_status.state}, app {app.app_status.state}")
try:
    headers = {"Authorization": f"Bearer {app_token(app.oauth2_app_client_id)}"}

    responses_call = requests.post(
        f"{app.url}/responses",
        json={"input": [{"role": "user", "content": QUESTION}], "custom_inputs": {"request_id": f"release-{uuid4()}"}},
        headers=headers,
        timeout=300,
    )
    body = responses_call.json() if responses_call.ok else {}
    answer = "".join(part.get("text", "") for item in body.get("output", []) for part in item.get("content", []))
    check_answer("/responses", responses_call.status_code, answer)
    trace_id = body["custom_outputs"]["trace_id"]

    ui_call = requests.post(
        f"{app.url}/api/chat",
        json={"conversation_id": f"release-{uuid4()}", "question": QUESTION},
        headers=headers,
        timeout=300,
    )
    check_answer("/api/chat", ui_call.status_code, ui_call.json().get("markdown", "") if ui_call.ok else "")

    configure_tracing(cfg)
    trace = find_trace(trace_id)
    tags = {key: value for key, value in trace.info.tags.items() if not key.startswith("mlflow.")}
    logger.info(f"Trace {trace_id}: {trace.info.state}, {len(trace.data.spans)} spans, tags {tags}")
    if tags.get("deployment") != "app" or (
        dbutils.widgets.get("git_sha") and tags.get("git_sha") != dbutils.widgets.get("git_sha")
    ):
        raise RuntimeError(f"Trace tags don't match this release: {tags}")
    logger.info("App verified: both doors answer with documentation links, and the trace is in Unity Catalog")
finally:
    if (
        dbutils.widgets.get("stop_app") == "true"
        and w.apps.get(name=app_name).compute_status.state != ComputeState.STOPPED
    ):
        w.apps.stop_and_wait(name=app_name)
        logger.info(f"Stopped App {app_name}")
