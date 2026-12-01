"""The Docs Curator Databricks App: a chat UI (model, view, controller) and the Responses API, on one server.

Browser            → controllers (GET /, POST /api/chat, GET /api/conversations/{id}) → models.ChatService
OpenAI client, CD  → POST /responses (MLflow AgentServer) → responses adapter       → models.ChatService
models.ChatService → DocsCuratorAgent.chat (traced) → answer, sources, trace id     → views (Jinja2, chat.js)
"""
