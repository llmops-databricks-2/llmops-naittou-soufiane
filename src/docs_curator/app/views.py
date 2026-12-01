"""View helpers of the chat App: Jinja2 templates and Markdown rendered without raw HTML.

Answers are Markdown written by a model: they are rendered on the server with raw HTML disabled, so an answer
(or a question echoed back) can't inject markup or script into the page.
"""

from pathlib import Path

from fastapi.templating import Jinja2Templates
from markdown_it import MarkdownIt

HERE = Path(__file__).parent
TEMPLATES = Jinja2Templates(directory=HERE / "templates")
STATIC_DIR = HERE / "static"

# commonmark with tables; html=False escapes any raw HTML, and markdown-it refuses javascript: links
_markdown = MarkdownIt("commonmark", {"html": False}).enable("table")


def render_markdown(text: str) -> str:
    """Render an answer's Markdown to safe HTML."""
    return _markdown.render(text)
