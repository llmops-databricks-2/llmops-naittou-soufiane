"""Model of the chat App: conversations owned by their user, answered by the agent.

A conversation is the agent's Lakebase session `<user email>/<conversation id>`: the user part comes from the
Databricks Apps proxy (x-forwarded-email), never from the browser, so a user can only reach their own sessions.
"""

import json
import re
import time
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field

from docs_curator.agent import AgentTurn
from docs_curator.memory import is_answer

# Conversation ids are made by the browser (crypto.randomUUID) or the caller: keep them to a safe alphabet
CONVERSATION_ID = re.compile(r"^[A-Za-z0-9-]{1,64}$")
# Markdown links of an answer: [title](https://...)
MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
LOCAL_USER = "local"


class Agent(Protocol):
    """What the chat needs from DocsCuratorAgent."""

    memory: object

    def chat(self, question: str, session_id: str | None = None, request_id: str | None = None) -> AgentTurn:
        """Answer one question of a session."""
        ...


class Source(BaseModel):
    """A documentation page the answer links to."""

    title: str
    url: str


class Step(BaseModel):
    """One tool call of the turn, as the UI shows it: which tool, asked what."""

    tool: str
    detail: str


class ChatRequest(BaseModel):
    """A question sent from the chat UI."""

    conversation_id: str = Field(..., pattern=CONVERSATION_ID.pattern)
    question: str = Field(..., min_length=1, max_length=4000)


class ChatMessage(BaseModel):
    """A question or an answer of a conversation, as shown in the UI."""

    role: str
    markdown: str
    sources: list[Source] = []


class ChatReply(ChatMessage):
    """The agent's answer to a question, with the trace that recorded it."""

    role: str = "assistant"
    conversation_id: str
    trace_id: str | None = None
    tools: list[str] = []
    steps: list[Step] = []
    duration_ms: int | None = None


def cited_sources(markdown: str) -> list[Source]:
    """Return the distinct pages an answer links to, in order."""
    seen: dict[str, str] = {}
    for title, url in MARKDOWN_LINK.findall(markdown):
        seen.setdefault(url, title)
    return [Source(title=title, url=url) for url, title in seen.items()]


def step(call: dict[str, Any]) -> Step:
    """Describe a tool call for the UI: the search query and its filters, or the question asked to Genie."""
    name = call["function"]["name"]
    try:
        arguments = json.loads(call["function"].get("arguments") or "{}")
    except json.JSONDecodeError:
        arguments = {}
    if name == "search_docs":
        filters = [f"{key}={arguments[key]}" for key in ("product_area", "has_code") if arguments.get(key) is not None]
        detail = arguments.get("query", "") + (f" ({', '.join(filters)})" if filters else "")
        return Step(tool="search_docs", detail=detail)
    if name.startswith("query_space_"):
        return Step(tool="genie", detail=arguments.get("query", ""))
    if name.startswith("poll_response_"):
        return Step(tool="genie", detail="waiting for the result")
    return Step(tool=name, detail=json.dumps(arguments)[:200])


def session_id(user: str | None, conversation_id: str) -> str:
    """Return the agent session of a user's conversation; raise ValueError for an unsafe conversation id."""
    if not CONVERSATION_ID.match(conversation_id):
        raise ValueError("conversation_id must be 1-64 letters, digits or hyphens")
    return f"{user or LOCAL_USER}/{conversation_id}"


class ChatService:
    """Ask the agent within a user's conversation, and read the conversation back."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent

    def ask(self, user: str | None, conversation_id: str, question: str, request_id: str | None = None) -> ChatReply:
        """Answer a question in the user's conversation; the turn is saved to its memory."""
        started = time.perf_counter()
        turn = self.agent.chat(
            question, session_id=session_id(user, conversation_id), request_id=request_id or str(uuid4())
        )
        return ChatReply(
            conversation_id=conversation_id,
            markdown=turn.answer,
            sources=cited_sources(turn.answer),
            trace_id=turn.trace_id,
            tools=[call["function"]["name"] for call in turn.tool_calls],
            steps=[step(call) for call in turn.tool_calls],
            duration_ms=round((time.perf_counter() - started) * 1000),
        )

    def history(self, user: str | None, conversation_id: str) -> list[ChatMessage]:
        """Return the questions and answers of the user's conversation, oldest first."""
        if self.agent.memory is None:
            return []
        messages = self.agent.memory.load_messages(session_id(user, conversation_id))
        return [
            ChatMessage(
                role=message["role"],
                markdown=message.get("content") or "",
                sources=cited_sources(message.get("content") or "") if message["role"] == "assistant" else [],
            )
            for message in messages
            if is_answer(message)
        ]
