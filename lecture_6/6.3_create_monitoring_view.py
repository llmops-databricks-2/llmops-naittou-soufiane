# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Create the live monitoring view: one row per App request, read from the trace tables when queried."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Lecture 6.3: The live monitoring view
# MAGIC
# MAGIC `<catalog>.<schema>.docs_curator_monitoring_live` is a view, not a copy: every query reads the current
# MAGIC spans and feedback of the App's traces. Columns: request time and hour, hashed user, conversation, git
# MAGIC sha, latency, model and tool calls, prompt and completion tokens, **estimated** cost (tokens × the prices
# MAGIC of `project_config.yml`, an assumption), errors and failing spans, fallback answers, and the latest
# MAGIC production scores (1 pass, 0 fail, NULL not scored). The dashboard is built on it.

# COMMAND ----------

from databricks.sdk.runtime import dbutils
from loguru import logger
from pyspark.sql import SparkSession

from docs_curator.config import load_config
from docs_curator.monitoring import VIEW_NAME, monitoring_view_sql

spark = SparkSession.builder.getOrCreate()
dbutils.widgets.text("env", "dev")
env = dbutils.widgets.get("env")
cfg = load_config("../project_config.yml", env=env)

spark.sql(monitoring_view_sql(cfg, env))
view = f"{cfg.full_schema_name}.{VIEW_NAME}"
logger.info(f"Created {view}")

# COMMAND ----------

display(spark.sql(f"SELECT * FROM {view} ORDER BY request_time DESC LIMIT 20"))  # noqa: F821

# COMMAND ----------

display(  # noqa: F821
    spark.sql(
        f"""
        SELECT count(*) AS requests,
            round(avg(latency_seconds), 1) AS avg_latency_s,
            round(percentile(latency_seconds, 0.95), 1) AS p95_latency_s,
            round(avg(total_tokens)) AS avg_tokens,
            round(sum(estimated_cost_usd), 4) AS estimated_cost_usd,
            round(avg(estimated_cost_usd) * 1000, 3) AS estimated_usd_per_1000_requests,
            round(avg(has_error), 3) AS error_rate,
            round(avg(cited_urls_retrieved), 3) AS cited_urls_pass_rate,
            round(avg(answered_with_source), 3) AS answered_with_source_pass_rate,
            round(avg(grounded_answer), 3) AS grounded_pass_rate,
            count(grounded_answer) AS judged
        FROM {view}
        """
    )
)
