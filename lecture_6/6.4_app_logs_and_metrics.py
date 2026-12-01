# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Explore the App's own telemetry: its logs and HTTP metrics in Unity Catalog. Read-only."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Lecture 6.4: App logs and metrics
# MAGIC
# MAGIC Besides MLflow traces (what the agent did), the App exports its own telemetry (resources/docs_agent_app.yml):
# MAGIC
# MAGIC | Table | Holds |
# MAGIC |---|---|
# MAGIC | `app_otel_logs` | the App's stdout/stderr (uvicorn, loguru) and platform lines (build, start, HTTP access) |
# MAGIC | `app_otel_metrics` | `app.http.request.duration`: a delta histogram per route, method and status, every 30 s |
# MAGIC | `app_otel_spans` | platform-level spans of the App |
# MAGIC
# MAGIC Logs can hold user content (questions in error messages): treat the table as sensitive.

# COMMAND ----------

from databricks.sdk.runtime import dbutils
from pyspark.sql import SparkSession

from docs_curator.config import load_config

spark = SparkSession.builder.getOrCreate()
dbutils.widgets.text("env", "dev")
cfg = load_config("../project_config.yml", env=dbutils.widgets.get("env"))
logs, metrics = f"{cfg.full_schema_name}.app_otel_logs", f"{cfg.full_schema_name}.app_otel_metrics"
app = {"app_name": cfg.app_name}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. What the App wrote, newest first

# COMMAND ----------

display(  # noqa: F821
    spark.sql(
        f"SELECT time, severity_text, body FROM {logs} WHERE service_name = :app_name ORDER BY time DESC LIMIT 100",
        args=app,
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Log volume per severity and hour
# MAGIC
# MAGIC Severity is the logger's level, not an HTTP status: access lines can be `UNKNOWN`.

# COMMAND ----------

display(  # noqa: F821
    spark.sql(
        f"""
        SELECT date_trunc('HOUR', time) AS hour, coalesce(severity_text, 'UNKNOWN') AS severity, count(*) AS lines
        FROM {logs} WHERE service_name = :app_name GROUP BY ALL ORDER BY hour DESC, severity
        """,
        args=app,
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Errors and the agent's warnings (failed tools, memory, empty model answers)

# COMMAND ----------

display(  # noqa: F821
    spark.sql(
        f"""
        SELECT time, severity_text, body FROM {logs}
        WHERE service_name = :app_name
          AND (upper(severity_text) IN ('ERROR', 'FATAL', 'WARN', 'WARNING')
               OR try_cast(body AS STRING) RLIKE 'Traceback|ERROR|WARNING|Could not (save|load) session|Tool .* failed')
        ORDER BY time DESC LIMIT 100
        """,
        args=app,
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. HTTP metrics: requests, statuses and mean duration per route
# MAGIC
# MAGIC Delta histograms: each row counts the requests since the previous export, so `SUM(count)` is the number
# MAGIC of requests and `SUM(sum) / SUM(count)` the mean duration. Only requests reaching the App are counted.

# COMMAND ----------

display(  # noqa: F821
    spark.sql(
        f"""
        SELECT try_cast(histogram.attributes:['http.route'] AS STRING) AS route,
            try_cast(histogram.attributes:['http.request.method'] AS STRING) AS method,
            try_cast(histogram.attributes:['http.response.status_code'] AS INT) AS status,
            sum(histogram.count) AS requests,
            round(sum(histogram.sum) / nullif(sum(histogram.count), 0), 2) AS mean_seconds,
            max(time) AS latest
        FROM {metrics}
        WHERE service_name = :app_name AND name = 'app.http.request.duration'
        GROUP BY ALL ORDER BY requests DESC
        """,
        args=app,
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Logs against traces
# MAGIC
# MAGIC The same request seen three ways: an HTTP metric point (`/responses`, 200), access log lines, and an MLflow
# MAGIC trace with its spans and scores (`docs_curator_monitoring_live`). The trace says what the agent did; the
# MAGIC logs and metrics say what the server did, including requests that failed before the agent ran.

# COMMAND ----------

display(  # noqa: F821
    spark.sql(
        f"""
        SELECT 'http metric points (/responses)' AS source, sum(histogram.count) AS requests FROM {metrics}
        WHERE service_name = :app_name AND name = 'app.http.request.duration'
          AND try_cast(histogram.attributes:['http.route'] AS STRING) = '/responses'
        UNION ALL
        SELECT 'traces in the monitoring view', count(*) FROM {cfg.full_schema_name}.docs_curator_monitoring_live
        """,
        args=app,
    )
)
