"""Grants a release makes so the App can run: who may read what, applied by the deploying identity.

App service principal (created with the App)  → USE CATALOG, USE SCHEMA, READ SECRET on the two secrets
Runtime service principal (in the secrets)    → SELECT + MODIFY on the trace tables, SELECT on trace views,
                                                CAN_RUN on the environment's Genie space
Everything else the runtime principal uses (AI Gateway, embeddings, Lakebase, warehouse) is provisioned with
the environment. See docs/lecture_5.md, "Identities".
"""

from urllib.parse import quote

from databricks.sdk import WorkspaceClient
from loguru import logger

from docs_curator.config import ProjectConfig

SECRET_KEYS = ("databricks_client_id", "databricks_client_secret")
TRACE_TABLE_PREFIX = "llmops_"


def _grant(
    workspace: WorkspaceClient, securable_type: str, full_name: str, principal: str, privileges: list[str]
) -> None:
    """Add privileges on a Unity Catalog securable (REST: READ_SECRET isn't in this SDK's Privilege enum)."""
    workspace.api_client.do(
        "PATCH",
        f"/api/2.1/unity-catalog/permissions/{securable_type}/{quote(full_name, safe='')}",
        body={"changes": [{"principal": principal, "add": privileges}]},
    )


def grant_app_secret_access(workspace: WorkspaceClient, config: ProjectConfig, app_principal: str) -> None:
    """Let the App's own principal read only the two secrets holding the runtime principal's credentials."""
    _grant(workspace, "catalog", config.catalog, app_principal, ["USE_CATALOG"])
    _grant(workspace, "schema", config.full_schema_name, app_principal, ["USE_SCHEMA"])
    for key in SECRET_KEYS:
        _grant(workspace, "secret", f"{config.full_schema_name}.{key}", app_principal, ["READ_SECRET"])
    logger.info(f"App principal {app_principal}: READ_SECRET on {config.full_schema_name}.{{{', '.join(SECRET_KEYS)}}}")


def grant_trace_access(workspace: WorkspaceClient, config: ProjectConfig, runtime_principal: str) -> list[str]:
    """Let the runtime principal write the environment's trace tables and read its trace views."""
    granted = []
    for table in workspace.tables.list(catalog_name=config.catalog, schema_name=config.schema):
        if table.name.startswith(TRACE_TABLE_PREFIX):
            is_view = str(table.table_type).endswith("VIEW")
            privileges = ["SELECT"] if is_view else ["SELECT", "MODIFY"]
            _grant(workspace, "table", f"{config.full_schema_name}.{table.name}", runtime_principal, privileges)
            granted.append(table.name)
    logger.info(f"Runtime principal {runtime_principal}: trace access on {granted}")
    return granted


def grant_genie_access(workspace: WorkspaceClient, space_id: str, runtime_principal: str) -> None:
    """Let the runtime principal ask the environment's Genie space."""
    workspace.api_client.do(
        "PATCH",
        f"/api/2.0/permissions/genie/{space_id}",
        body={"access_control_list": [{"service_principal_name": runtime_principal, "permission_level": "CAN_RUN"}]},
    )
    logger.info(f"Runtime principal {runtime_principal}: CAN_RUN on Genie space {space_id}")
