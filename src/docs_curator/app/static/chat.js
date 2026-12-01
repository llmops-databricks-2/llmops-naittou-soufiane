// View logic of the chat page: send questions to POST /api/chat and bring the replies to life.
// Safety: user text, steps, sources and code are inserted with textContent; the answer body is HTML the
// server rendered from Markdown with raw HTML disabled.
(() => {
  const STORAGE_KEY = "docs-curator-conversation";
  const PHASES = ["Reading your question", "Searching the documentation", "Checking the sources", "Writing the answer"];
  const STEP_ICONS = { search_docs: "⌕", genie: "▦" };
  const STEP_LABELS = { search_docs: "Searched the docs", genie: "Asked Genie" };

  const messages = document.getElementById("messages");
  const hero = document.getElementById("empty-state");
  const form = document.getElementById("ask-form");
  const input = document.getElementById("question");
  const send = document.getElementById("send");
  const thinkingTemplate = document.getElementById("thinking-template");

  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };

  function conversationId() {
    let id = sessionStorage.getItem(STORAGE_KEY);
    if (!id) {
      id = crypto.randomUUID();
      sessionStorage.setItem(STORAGE_KEY, id);
    }
    return id;
  }

  function scrollDown() {
    messages.scrollTop = messages.scrollHeight;
  }

  function message(role) {
    hero.hidden = true;
    const article = el("article", `message ${role}`);
    if (role !== "user") article.appendChild(el("div", "avatar", "◆"));
    const bubble = el("div", "bubble");
    article.appendChild(bubble);
    messages.appendChild(article);
    scrollDown();
    return bubble;
  }

  function showQuestion(text) {
    message("user").textContent = text;
  }

  // Code blocks: a bar with the language and a copy button; YAML gets light highlighting
  function highlightYaml(code) {
    const source = code.textContent;
    code.textContent = "";
    for (const line of source.split("\n")) {
      const comment = line.indexOf(" #") >= 0 ? line.indexOf(" #") : line.trimStart().startsWith("#") ? line.indexOf("#") : -1;
      const body = comment >= 0 ? line.slice(0, comment) : line;
      const match = body.match(/^(\s*-?\s*)([\w.$\-{}]+)(:)(.*)$/);
      if (match) {
        code.append(match[1]);
        code.appendChild(el("span", "tok-key", match[2]));
        code.append(match[3]);
        const value = match[4];
        const kind = /^\s*["'].*["']\s*$/.test(value) ? "tok-string" : /^\s*-?\d+(\.\d+)?\s*$/.test(value) ? "tok-number" : "";
        if (kind) code.appendChild(el("span", kind, value));
        else code.append(value);
      } else {
        code.append(body);
      }
      if (comment >= 0) code.appendChild(el("span", "tok-comment", line.slice(comment)));
      code.append("\n");
    }
  }

  function decorateCode(answer) {
    for (const pre of answer.querySelectorAll("pre")) {
      const code = pre.querySelector("code");
      const language = ((code && code.className.match(/language-(\w+)/)) || [])[1] || "text";
      if (code && /^(ya?ml)$/.test(language)) highlightYaml(code);
      const block = el("div", "codeblock");
      const bar = el("div", "codeblock-bar");
      bar.appendChild(el("span", "", language));
      const copy = el("button", "copy", "Copy");
      copy.type = "button";
      copy.addEventListener("click", async () => {
        await navigator.clipboard.writeText(pre.textContent.replace(/\n$/, ""));
        copy.textContent = "Copied ✓";
        copy.classList.add("done");
        setTimeout(() => {
          copy.textContent = "Copy";
          copy.classList.remove("done");
        }, 1600);
      });
      bar.appendChild(copy);
      pre.replaceWith(block);
      block.append(bar, pre);
    }
  }

  function pagePath(url) {
    try {
      const parts = new URL(url).pathname.split("/").filter(Boolean).filter((part) => !["aws", "en"].includes(part));
      return parts.join(" › ") || new URL(url).host;
    } catch {
      return url;
    }
  }

  function showAnswer(reply, animate = true) {
    const bubble = message("assistant");

    if (reply.steps && reply.steps.length) {
      const steps = el("div", "steps");
      reply.steps.forEach((step, index) => {
        if (step.detail === "waiting for the result") return;
        const chip = el("div", "step");
        chip.style.animationDelay = `${index * 0.08}s`;
        chip.appendChild(el("i", "step-icon", STEP_ICONS[step.tool] || "•"));
        chip.appendChild(el("b", "", STEP_LABELS[step.tool] || step.tool));
        chip.appendChild(el("span", "", step.detail));
        chip.title = step.detail;
        steps.appendChild(chip);
      });
      bubble.appendChild(steps);
    }

    const answer = el("div", "answer");
    answer.innerHTML = reply.html; // server-rendered, raw HTML disabled
    for (const link of answer.querySelectorAll("a")) {
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    }
    decorateCode(answer);
    if (animate) {
      [...answer.children].forEach((child, index) => (child.style.animationDelay = `${0.12 + index * 0.07}s`));
    }
    bubble.appendChild(answer);

    if (reply.sources && reply.sources.length) {
      const sources = el("div", "sources");
      reply.sources.forEach((source, index) => {
        const card = el("a", "source");
        card.href = source.url;
        card.target = "_blank";
        card.rel = "noopener noreferrer";
        card.style.animationDelay = `${0.2 + index * 0.06}s`;
        card.appendChild(el("span", "source-title", source.title));
        card.appendChild(el("span", "source-path", pagePath(source.url)));
        sources.appendChild(card);
      });
      bubble.appendChild(sources);
    }

    if (reply.trace_id || reply.duration_ms) {
      const meta = el("div", "meta");
      if (reply.duration_ms) meta.appendChild(el("span", "badge", `${(reply.duration_ms / 1000).toFixed(1)} s`));
      if (reply.trace_id) {
        const shortId = reply.trace_id.split("/").pop().slice(0, 12);
        const trace = el("button", "badge trace", `trace ${shortId}…`);
        trace.type = "button";
        trace.title = "Copy the MLflow trace id";
        trace.addEventListener("click", async () => {
          await navigator.clipboard.writeText(reply.trace_id);
          trace.textContent = "trace id copied ✓";
        });
        meta.appendChild(trace);
      }
      bubble.appendChild(meta);
    }
    scrollDown();
  }

  function showError(text) {
    message("error").textContent = text;
  }

  function thinking() {
    hero.hidden = true;
    const node = thinkingTemplate.content.firstElementChild.cloneNode(true);
    messages.appendChild(node);
    scrollDown();
    const text = node.querySelector(".thinking-text");
    let phase = 0;
    const timer = setInterval(() => {
      phase = Math.min(phase + 1, PHASES.length - 1);
      text.textContent = PHASES[phase];
    }, 2600);
    return () => {
      clearInterval(timer);
      node.remove();
    };
  }

  async function ask(question) {
    showQuestion(question);
    const done = thinking();
    send.disabled = true;
    try {
      const response = await fetch("api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conversation_id: conversationId(), question }),
      });
      done();
      if (!response.ok) {
        showError(`The agent couldn't answer (HTTP ${response.status}). Try again in a moment.`);
        return;
      }
      showAnswer(await response.json());
    } catch {
      done();
      showError("The App can't be reached. Check your connection and try again.");
    } finally {
      send.disabled = false;
      input.focus();
    }
  }

  async function loadConversation() {
    const response = await fetch(`api/conversations/${conversationId()}`);
    if (!response.ok) return;
    for (const item of await response.json()) {
      if (item.role === "user") showQuestion(item.markdown);
      else showAnswer(item, false);
    }
  }

  function autosize() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 200)}px`;
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question || send.disabled) return;
    input.value = "";
    autosize();
    ask(question);
  });
  input.addEventListener("input", autosize);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
  for (const card of document.querySelectorAll(".suggestion")) {
    card.addEventListener("click", () => ask(card.dataset.question));
  }
  function startOver(event) {
    if (event) event.preventDefault();
    sessionStorage.removeItem(STORAGE_KEY);
    for (const node of messages.querySelectorAll(".message")) node.remove();
    hero.hidden = false;
    messages.scrollTop = 0;
    input.focus();
  }
  document.getElementById("new-conversation").addEventListener("click", startOver);
  document.getElementById("home").addEventListener("click", startOver);

  loadConversation();
  input.focus();
})();
