"""Adapter between the Responses API (POST /responses, OpenAI clients, CD) and the chat model.

ResponsesAgentRequest
   ↓ to_question: the last user message is the question; custom_inputs.session_id picks a stored conversation,
     otherwise the earlier messages of the request are the history
ChatService / agent.chat
   ↓ to_response: one output text item, with the trace id and tools called in custom_outputs
ResponsesAgentResponse
"""

from dataclasses import dataclass
from typing import Any

from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse

from docs_curator.agent import AgentTurn


@dataclass
class Question:
    """What the agent is asked by one Responses request."""

    question: str
    history: list[dict[str, str]]
    conversation_id: str | None
    request_id: str | None


def message_text(content: str | list[dict[str, Any]] | None) -> str:
    """Return the text of a Responses message: a string, or text parts (input_text, output_text)."""
    if content is None or isinstance(content, str):
        return content or ""
    return "".join(part.get("text", "") for part in content if isinstance(part, dict))


def to_question(request: ResponsesAgentRequest) -> Question:
    """Read the question, its history and the conversation from a Responses request."""
    messages = []
    for item in request.input:
        data = item.model_dump() if hasattr(item, "model_dump") else dict(item)
        if data.get("role") in ("user", "assistant"):
            messages.append({"role": data["role"], "content": message_text(data.get("content"))})
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("The last input message must be the user's question")
    custom = request.custom_inputs or {}
    return Question(
        question=messages[-1]["content"],
        history=messages[:-1],
        conversation_id=custom.get("conversation_id") or custom.get("session_id"),
        request_id=custom.get("request_id"),
    )


def to_response(turn: AgentTurn, response_id: str) -> ResponsesAgentResponse:
    """Wrap the agent's answer as a Responses output, with the trace id and the tools called."""
    return ResponsesAgentResponse(
        output=[ResponsesAgent.create_text_output_item(text=turn.answer, id=response_id)],
        custom_outputs={
            "trace_id": turn.trace_id,
            "tools_called": [call["function"]["name"] for call in turn.tool_calls],
        },
    )
