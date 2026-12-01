"""Entry point of the Docs Curator App: MLflow AgentServer (/responses) with the chat UI mounted on it.

uv run start-app
   ↓ DOCS_CURATOR_ENV picks the environment of project_config.yml
   ↓ in a Databricks App: switch to the environment's service principal (identity.use_runtime_identity)
   ↓ traces to the environment's experiment (tracing.configure_tracing), deployment tag "app"
AgentServer app: POST /responses, GET /health, and the controllers (GET /, /api/...) and /static;
HTTP request metrics to the App's UC telemetry tables when the platform configures export (http_metrics)
"""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import cache
from uuid import uuid4

from databricks.sdk import WorkspaceClient
from fastapi import FastAPI
from loguru import logger
from mlflow.genai.agent_server import AgentServer, get_request_headers, invoke, stream
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse, ResponsesAgentStreamEvent

from docs_curator.agent import DocsCuratorAgent
from docs_curator.app.controllers import mount_views
from docs_curator.app.http_metrics import configure_http_metrics
from docs_curator.app.identity import use_runtime_identity
from docs_curator.app.models import ChatService, session_id
from docs_curator.app.responses_api import to_question, to_response
from docs_curator.config import ProjectConfig, load_config
from docs_curator.genie import find_genie_space
from docs_curator.tracing import configure_tracing, version_tags


def app_config() -> ProjectConfig:
    """Load the App's environment from project_config.yml (DOCS_CURATOR_ENV, dev by default)."""
    return load_config("project_config.yml", env=os.environ.get("DOCS_CURATOR_ENV", "dev"))


@cache
def chat_service() -> ChatService:
    """Build the agent once: runtime identity, tracing, Genie space of the environment, Lakebase memory."""
    config = app_config()
    env = os.environ.get("DOCS_CURATOR_ENV", "dev")
    if os.environ.get("DATABRICKS_APP_NAME"):
        use_runtime_identity(config)
    workspace = WorkspaceClient()
    os.environ.setdefault("MLFLOW_TRACKING_URI", "databricks")
    configure_tracing(config)
    config.genie_space_id = config.genie_space_id or find_genie_space(workspace, config)
    tags = version_tags(env, config.llm_endpoint, config.genie_space_id, deployment="app")
    agent = DocsCuratorAgent.from_config(config, workspace, trace_tags=tags)
    logger.info(f"Agent ready for {env}: tools {list(agent.tools)}, tags {tags}")
    return ChatService(agent)


@invoke()
def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Answer a Responses request: in a stored conversation if it names one, else from its own messages."""
    question = to_question(request)
    service = chat_service()
    user = get_request_headers().get("x-forwarded-email")
    session = session_id(user, question.conversation_id) if question.conversation_id else None
    turn = service.agent.chat(
        question.question,
        session_id=session,
        request_id=question.request_id or str(uuid4()),
        history=None if session else question.history,
    )
    return to_response(turn, response_id=f"resp-{uuid4().hex}")


@stream()
def stream_handler(request: ResponsesAgentRequest):  # noqa: ANN201 - a generator of stream events
    """Stream a Responses request as one completed output item (the agent doesn't stream tokens)."""
    response = invoke_handler(request)
    for item in response.output:
        yield ResponsesAgentStreamEvent(type="response.output_item.done", item=item)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create the agent at startup, so the first question doesn't wait for it, and share it with the UI."""
    app.state.chat_service = chat_service()
    yield


agent_server = AgentServer("ResponsesAgent")
app = agent_server.app
app.router.lifespan_context = lifespan
mount_views(app)
metrics_provider = configure_http_metrics(app)


def main() -> None:
    """Run the App server on the port Databricks Apps gives (DATABRICKS_APP_PORT, 8000 by default)."""
    import uvicorn  # noqa: PLC0415 - only needed to run the server

    uvicorn.run("docs_curator.app.server:app", host="0.0.0.0", port=int(os.environ.get("DATABRICKS_APP_PORT", "8000")))  # noqa: S104 - Apps routes to this port
