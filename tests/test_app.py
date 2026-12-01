"""Tests for the chat App: controllers, conversations owned by users, safe rendering, Responses API, identity."""

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mlflow.types.responses import ResponsesAgentRequest

from docs_curator.agent import AgentTurn
from docs_curator.app import identity, server
from docs_curator.app.controllers import mount_views
from docs_curator.app.models import ChatService, cited_sources, session_id
from docs_curator.app.responses_api import to_question, to_response
from docs_curator.app.views import STATIC_DIR

PAGE = "https://docs.databricks.com/aws/en/dev-tools/bundles/run-as"


class FakeMemory:
    """Session store keyed by session id."""

    def __init__(self) -> None:
        self.sessions: dict[str, list[dict]] = {}

    def load_messages(self, session: str) -> list[dict]:
        """Return a session's messages."""
        return self.sessions.get(session, [])


class FakeAgent:
    """Answers with a fixed Markdown text and records each call."""

    def __init__(self, answer: str = f"Use `run_as`. See [Run as]({PAGE}).") -> None:
        self.answer = answer
        self.memory = FakeMemory()
        self.calls: list[dict] = []

    def chat(
        self, question: str, session_id: str | None = None, request_id: str | None = None, history: list | None = None
    ) -> AgentTurn:
        """Answer, and store the turn under the session like the Lakebase memory."""
        self.calls.append(
            {"question": question, "session_id": session_id, "request_id": request_id, "history": history}
        )
        messages = [{"role": "assistant", "content": self.answer}]
        if session_id:
            self.memory.sessions.setdefault(session_id, []).extend([{"role": "user", "content": question}, *messages])
        arguments = '{"query": "run_as service principal", "product_area": "bundles"}'
        call = {"id": "1", "type": "function", "function": {"name": "search_docs", "arguments": arguments}}
        return AgentTurn(
            answer=self.answer,
            messages=[{"role": "assistant", "content": "", "tool_calls": [call]}, *messages],
            trace_id="tr-123",
        )


@pytest.fixture
def agent() -> FakeAgent:
    """Build a fake agent."""
    return FakeAgent()


@pytest.fixture
def client(agent: FakeAgent) -> TestClient:
    """Build the controllers on a bare FastAPI app with the fake agent."""
    app = FastAPI()
    mount_views(app, ChatService(agent))
    return TestClient(app)


ALICE = {"x-forwarded-email": "alice@example.com"}
BOB = {"x-forwarded-email": "bob@example.com"}


def test_chat_page_renders(client: TestClient) -> None:
    """The page shows the chat and the signed-in user."""
    page = client.get("/", headers=ALICE)
    assert page.status_code == 200
    assert "Docs Curator" in page.text and "alice@example.com" in page.text


def test_ask_answers_in_the_users_conversation(client: TestClient, agent: FakeAgent) -> None:
    """The conversation becomes the session <user>/<conversation>; the reply carries HTML, sources and trace."""
    reply = client.post("/api/chat", json={"conversation_id": "c-1", "question": "Run as SP?"}, headers=ALICE)
    assert reply.status_code == 200
    body = reply.json()
    assert agent.calls[0]["session_id"] == "alice@example.com/c-1"
    assert body["sources"] == [{"title": "Run as", "url": PAGE}]
    assert body["trace_id"] == "tr-123" and body["tools"] == ["search_docs"]
    assert "<code>run_as</code>" in body["html"]
    assert body["steps"] == [{"tool": "search_docs", "detail": "run_as service principal (product_area=bundles)"}]
    assert body["duration_ms"] >= 0


def test_conversations_are_private_to_their_user(client: TestClient) -> None:
    """Bob reading Alice's conversation id gets his own (empty) session, not hers."""
    client.post("/api/chat", json={"conversation_id": "c-1", "question": "Hi"}, headers=ALICE)
    assert [m["role"] for m in client.get("/api/conversations/c-1", headers=ALICE).json()] == ["user", "assistant"]
    assert client.get("/api/conversations/c-1", headers=BOB).json() == []


def test_answers_cannot_inject_html(agent: FakeAgent, client: TestClient) -> None:
    """Raw HTML and javascript: links in a model answer are escaped or dropped."""
    agent.answer = "<script>alert(1)</script> [x](javascript:alert(1))"
    html = client.post("/api/chat", json={"conversation_id": "c-2", "question": "q"}).json()["html"]
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert 'href="javascript:' not in html


@pytest.mark.parametrize("conversation_id", ["../other", "a b", "x" * 65, ""])
def test_unsafe_conversation_ids_are_rejected(client: TestClient, conversation_id: str) -> None:
    """Conversation ids can't reach outside the user's namespace."""
    response = client.post("/api/chat", json={"conversation_id": conversation_id, "question": "q"})
    assert response.status_code == 422
    with pytest.raises(ValueError):
        session_id("alice@example.com", conversation_id)


def test_without_a_signed_in_user_sessions_are_local() -> None:
    """Locally (no Apps proxy) conversations belong to 'local'."""
    assert session_id(None, "c-1") == "local/c-1"


def test_cited_sources_are_distinct_and_ordered() -> None:
    """Each linked page is listed once, in order of appearance."""
    sources = cited_sources(f"[A]({PAGE}) then [B](https://x.test/b) and [A again]({PAGE})")
    assert [s.url for s in sources] == [PAGE, "https://x.test/b"]


def test_to_question_reads_history_and_conversation() -> None:
    """The last user message is the question; earlier ones are its history; custom inputs name the conversation."""
    request = ResponsesAgentRequest(
        input=[
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
            {"role": "user", "content": "follow-up"},
        ],
        custom_inputs={"session_id": "c-9", "request_id": "r-1"},
    )
    question = to_question(request)
    assert question.question == "follow-up"
    assert question.history == [{"role": "user", "content": "first"}, {"role": "assistant", "content": "answer"}]
    assert (question.conversation_id, question.request_id) == ("c-9", "r-1")


def test_to_question_needs_a_final_user_message() -> None:
    """A request ending with an assistant message has no question."""
    with pytest.raises(ValueError):
        to_question(ResponsesAgentRequest(input=[{"role": "assistant", "content": "hi"}]))


def test_to_response_carries_trace_and_tools(agent: FakeAgent) -> None:
    """The Responses output holds the answer text, the trace id and the tools called."""
    response = to_response(agent.chat("q"), response_id="resp-1")
    assert response.output[0].content[0]["text"] == agent.answer
    assert response.custom_outputs == {"trace_id": "tr-123", "tools_called": ["search_docs"]}


def test_responses_endpoint_end_to_end(monkeypatch: pytest.MonkeyPatch, agent: FakeAgent) -> None:
    """POST /responses on the real AgentServer app reaches the agent with the request's history."""
    monkeypatch.setattr(server, "chat_service", lambda: ChatService(agent))
    with TestClient(server.app) as app_client:
        response = app_client.post("/responses", json={"input": [{"role": "user", "content": "Run as SP?"}]})
        assert app_client.get("/health").json() == {"status": "healthy"}
        assert app_client.get("/").status_code == 200
        assert app_client.get("/static/chat.js").status_code == 200
    assert response.status_code == 200
    assert response.json()["custom_outputs"]["trace_id"] == "tr-123"
    assert agent.calls[0]["history"] == [] and agent.calls[0]["session_id"] is None


def test_runtime_identity_comes_from_uc_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """The App reads the environment principal's id and secret from its schema and uses them afterwards."""
    requested = []

    class FakeApi:
        def do(self, method: str, path: str, query: dict) -> dict:
            requested.append(path)
            return {"effective_value": f"value-of-{path.rsplit('.', 1)[-1]}"}

    workspace = type("W", (), {"api_client": FakeApi(), "config": type("C", (), {"host": "https://h"})()})()
    config = type("Cfg", (), {"full_schema_name": "llmops_dev.me"})()
    for name in ("DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET", "DATABRICKS_HOST"):
        monkeypatch.delenv(name, raising=False)
    identity.use_runtime_identity(config, workspace)
    assert requested == [
        "/api/2.1/unity-catalog/secrets/llmops_dev.me.databricks_client_id",
        "/api/2.1/unity-catalog/secrets/llmops_dev.me.databricks_client_secret",
    ]
    assert os.environ["DATABRICKS_CLIENT_ID"] == "value-of-databricks_client_id"
    assert os.environ["DATABRICKS_HOST"] == "https://h"


def test_views_are_packaged() -> None:
    """The template and static files ship with the package (package-data)."""
    assert (STATIC_DIR / "chat.js").exists() and (STATIC_DIR / "chat.css").exists()
    assert (STATIC_DIR.parent / "templates" / "chat.html").exists()


def test_genie_steps_show_the_question() -> None:
    """Genie calls show the question asked, whatever the space id in the tool name."""
    from docs_curator.app.models import step

    call = {"function": {"name": "query_space_01f1", "arguments": '{"query": "pages per area"}'}}
    assert step(call).model_dump() == {"tool": "genie", "detail": "pages per area"}
    broken = {"function": {"name": "search_docs", "arguments": "not json"}}
    assert step(broken).detail == ""
