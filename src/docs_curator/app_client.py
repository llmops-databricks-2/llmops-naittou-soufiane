"""Call the deployed App as a client: an OAuth token for the App, then its Responses API.

Apps don't accept a workspace token directly: the caller's token is exchanged at the workspace's
/oidc/v1/token for a token whose audience is the App. Used by the release check (lecture 5) and the trace
generator (lecture 6). Tokens are never printed.
"""

from typing import Any

import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.apps import App


def app_token(workspace: WorkspaceClient, app: App) -> str:
    """Exchange the caller's token for an OAuth token scoped to the App."""
    caller_token = workspace.config.authenticate()["Authorization"].removeprefix("Bearer ")
    response = requests.post(
        f"{workspace.config.host}/oidc/v1/token",
        data={
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "subject_token": caller_token,
            "subject_token_type": "urn:databricks:params:oauth:token-type:personal-access-token",
            "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
            "scope": "all-apis",
            "audience": app.oauth2_app_client_id,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def ask(
    app: App, token: str, question: str, conversation_id: str | None = None, request_id: str | None = None
) -> tuple[int, dict[str, Any]]:
    """Send one question to the App's /responses; return the HTTP status and the JSON body ({} on error)."""
    custom_inputs = {
        key: value for key, value in (("session_id", conversation_id), ("request_id", request_id)) if value
    }
    response = requests.post(
        f"{app.url}/responses",
        json={"input": [{"role": "user", "content": question}], "custom_inputs": custom_inputs},
        headers={"Authorization": f"Bearer {token}"},
        timeout=300,
    )
    return response.status_code, response.json() if response.ok else {}


def answer_text(body: dict[str, Any]) -> str:
    """Return the text of a Responses body's output."""
    return "".join(part.get("text", "") for item in body.get("output", []) for part in item.get("content", []))
