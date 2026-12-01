"""Controllers of the chat App: HTTP in, ChatService calls, views or JSON out. No business logic here.

GET  /                                  the chat page (Jinja2 view)
POST /api/chat                          ask a question in a conversation → ChatReply (with rendered HTML)
GET  /api/conversations/{id}            the conversation's questions and answers
The user is the Databricks Apps proxy's x-forwarded-email header: set by the platform, not by the browser.
"""

from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from docs_curator.app.models import ChatMessage, ChatRequest, ChatService
from docs_curator.app.views import STATIC_DIR, TEMPLATES, render_markdown

router = APIRouter()


def mount_views(app: FastAPI, service: ChatService | None = None) -> None:
    """Add the chat routes and static files to an app; the service may be set later (at startup)."""
    app.include_router(router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    if service is not None:
        app.state.chat_service = service


def chat_service(request: Request) -> ChatService:
    """Return the App's ChatService, created at startup."""
    return request.app.state.chat_service


def current_user(request: Request) -> str | None:
    """Return the signed-in user's email, as forwarded by the Databricks Apps proxy."""
    return request.headers.get("x-forwarded-email")


def with_html(message: ChatMessage) -> dict[str, Any]:
    """Add the message's rendered HTML for the view."""
    return message.model_dump() | {"html": render_markdown(message.markdown)}


@router.get("/", response_class=HTMLResponse)
def chat_page(request: Request) -> HTMLResponse:
    """Render the chat page."""
    return TEMPLATES.TemplateResponse(request, "chat.html", {"user": current_user(request)})


@router.post("/api/chat")
def ask(body: ChatRequest, request: Request) -> dict[str, Any]:
    """Answer a question in the user's conversation."""
    reply = chat_service(request).ask(current_user(request), body.conversation_id, body.question)
    return with_html(reply)


@router.get("/api/conversations/{conversation_id}")
def conversation(conversation_id: str, request: Request) -> list[dict[str, Any]]:
    """Return the user's conversation, questions and answers, oldest first."""
    try:
        messages = chat_service(request).history(current_user(request), conversation_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return [with_html(message) for message in messages]
