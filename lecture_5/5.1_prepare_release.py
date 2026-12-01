# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Prepare an environment for the App: its Genie space and memory table, and the grants the App needs."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Lecture 5.1: Prepare a release
# MAGIC
# MAGIC Runs as the deploying identity (you in dev, the environment's deploy service principal in acc and prd),
# MAGIC after the bundle is deployed (the App and its service principal exist) and after the data jobs.
# MAGIC
# MAGIC ```text
# MAGIC Genie space of the catalog (created once, found by title)   memory table in Lakebase (created once)
# MAGIC App principal     → READ SECRET on <catalog>.<schema>.databricks_client_id / _secret
# MAGIC runtime principal → trace tables (SELECT, MODIFY), trace views (SELECT), Genie space (CAN_RUN)
# MAGIC ```

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.runtime import dbutils
from loguru import logger

from docs_curator.app.identity import read_secret
from docs_curator.app_permissions import grant_app_secret_access, grant_genie_access, grant_trace_access
from docs_curator.config import load_config
from docs_curator.genie import ensure_genie_space
from docs_curator.memory import LakebaseMemory

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("app_name", "")
env, app_name = dbutils.widgets.get("env"), dbutils.widgets.get("app_name")
cfg = load_config("../project_config.yml", env=env)
w = WorkspaceClient()
logger.info(f"Preparing {env} as {w.current_user.me().user_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Agent resources of the environment

# COMMAND ----------

space_id = ensure_genie_space(w, cfg)
LakebaseMemory(cfg.lakebase_project_id, cfg.memory_schema, w).ensure_schema()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Grants
# MAGIC
# MAGIC The App's principal only reads the two secrets; the runtime principal named in them does the work.

# COMMAND ----------

app = w.apps.get(name=app_name)
if not app.service_principal_client_id:
    raise RuntimeError(f"App {app_name} has no service principal yet: deploy the bundle first")
grant_app_secret_access(w, cfg, app.service_principal_client_id)

runtime_principal = read_secret(w, f"{cfg.full_schema_name}.databricks_client_id")
grant_trace_access(w, cfg, runtime_principal)
grant_genie_access(w, space_id, runtime_principal)
logger.info(f"App {app_name}: App principal {app.service_principal_client_id}, runtime principal {runtime_principal}")
