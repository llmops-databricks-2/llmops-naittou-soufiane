"""The identity the agent runs as inside the App.

The App's own service principal is created with the App and only holds READ SECRET on two UC secrets of its
environment's schema: the client id and secret of the environment's service principal, which has the agent's
access (AI Gateway, embeddings, Lakebase, Genie, trace tables). At startup the App reads them and every
WorkspaceClient created afterwards authenticates as that principal. See docs/lecture_5.md, "Identities".
"""

import os

from databricks.sdk import WorkspaceClient

from docs_curator.config import ProjectConfig

SECRETS = {"databricks_client_id": "DATABRICKS_CLIENT_ID", "databricks_client_secret": "DATABRICKS_CLIENT_SECRET"}


def read_secret(workspace: WorkspaceClient, full_name: str) -> str:
    """Return the value of a Unity Catalog secret (the SDK version in use has no method for it)."""
    response = workspace.api_client.do(
        "GET", f"/api/2.1/unity-catalog/secrets/{full_name}", query={"include_value": "true"}
    )
    return response["effective_value"]


def use_runtime_identity(config: ProjectConfig, workspace: WorkspaceClient | None = None) -> None:
    """Authenticate later WorkspaceClients as the environment's service principal; never log the values."""
    workspace = workspace or WorkspaceClient()
    values = {env: read_secret(workspace, f"{config.full_schema_name}.{key}") for key, env in SECRETS.items()}
    os.environ["DATABRICKS_HOST"] = workspace.config.host
    os.environ.update(values)
