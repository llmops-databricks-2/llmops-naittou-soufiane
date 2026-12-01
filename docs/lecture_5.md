# Lecture 5: the agent as a Databricks App, released by CI/CD

Lecture 5 builds blocks 2 and 3 of [the architecture](architecture.md): the agent of lectures 3–4 runs in a
Databricks App with a chat UI, and a release pipeline takes it from a merge to acc and, after approval, to prd.

## 1. The App (`src/docs_curator/app/`)

One server, two doors to the same agent: MLflow's AgentServer serves the Responses API, and our chat UI is
mounted on the same FastAPI app, organized as model, view and controller.

```mermaid
flowchart LR
    browser["Browser<br/>(signed-in user)"] -->|"GET /, POST /api/chat,<br/>GET /api/conversations/{id}"| ctrl
    client["OpenAI client, CD<br/>(OAuth token)"] -->|"POST /responses"| adapter

    subgraph app["Databricks App · docs-curator-naittou-&lt;env&gt;"]
        ctrl["Controllers<br/>controllers.py<br/>HTTP in, JSON or page out"]
        adapter["Responses adapter<br/>responses_api.py + server.py"]
        model["Model<br/>models.py · ChatService<br/>conversations owned by their user"]
        view["View<br/>views.py + templates/ + static/<br/>Markdown → safe HTML, chat.js"]
        ctrl --> model
        ctrl --> view
        adapter --> model
    end

    model --> agent["DocsCuratorAgent.chat<br/>(lectures 3–4, traced)"]
    agent --> tools["search_docs · Genie MCP<br/>Lakebase memory · AI Gateway"]
    agent -->|traces| uc[("UC trace tables<br/>&lt;catalog&gt;.&lt;schema&gt;.llmops_otel_*")]

    classDef box fill:#ffffff,stroke:#64748b,color:#0f172a
    class ctrl,adapter,model,view,agent,tools,browser,client box
```

| Part | File | Does | Doesn't |
|---|---|---|---|
| **Model** | `models.py` | `ChatService.ask` (one agent turn in the user's conversation, with sources, steps, trace id, duration), `ChatService.history`, Pydantic request and reply models | know about HTTP |
| **View** | `views.py`, `templates/chat.html`, `static/chat.js`, `static/chat.css` | render Markdown with raw HTML disabled; animate answers, steps, source cards, code blocks with copy | decide anything |
| **Controller** | `controllers.py` | map routes to the model and the view; read the user from `x-forwarded-email` | hold logic |
| **Responses API** | `responses_api.py`, `server.py` | `/responses` for OpenAI clients and CD: last user message is the question, earlier ones the history, `custom_inputs.session_id` a stored conversation | |

**Conversations belong to their user.** A conversation id from the browser becomes the Lakebase session
`<user email>/<conversation id>`. The email comes from the Apps proxy header `x-forwarded-email`, which the
platform sets, not the browser, so a user can't read another user's conversation by guessing its id
(`test_conversations_are_private_to_their_user`).

**Safe rendering.** Answers are Markdown written by a model. `markdown-it` renders them on the server with raw
HTML disabled (and refuses `javascript:` links); everything else (questions, steps, sources) is inserted with
`textContent` (`test_answers_cannot_inject_html`).

**The UI.** Black base with two accents only: red for the user and actions, teal for the agent and its
evidence. Welcome cards, a thinking indicator, answers revealed block by block, the agent's steps ("Searched the
docs: run_if values (product_area=bundles, has_code=False)"), source cards, YAML highlighting with copy, a
trace badge that copies the MLflow trace id.

**Started by** `uv run --no-dev start-app` (`--no-dev`: the default dependency group holds databricks-connect,
which the App doesn't need), from `pyproject.toml` and `uv.lock` in the repository root.

## 2. Identities

A release involves four identities. "Deploy service principal" and "runtime service principal" are the same
principal per environment in this project: a shortcut, see below.

| Identity | What it is | Created by | Does | Needs |
|---|---|---|---|---|
| **Deploy SP** `sp-deploy-naittou-soufiane-<env>` | one per environment (dev `d81f445c…`, acc `b58e6d88…`, prd `59a33c9d…`) | onboarding (`sp-onboarding-llmops`), 2026-11-03 | deploys the bundle, runs the data and release jobs (CD signs in as it with GitHub OIDC) | its schema, Lakebase project, experiment (provisioned) |
| **App SP** `app-<id> docs-curator-naittou-<env>` | the App's own identity (dev `c5550496…`) | Databricks, with the App; deleted with it | reads two UC secrets at startup | USE CATALOG, USE SCHEMA, READ SECRET ×2 (`release_prepare`) |
| **Runtime SP** | the deploy SP of the environment, whose OAuth client id and secret onboarding stored as `<catalog>.<schema>.databricks_client_id` / `databricks_client_secret` | onboarding | runs the agent: AI Gateway, embeddings, Lakebase (retrieval, memory), Genie, traces | provisioned, plus trace tables SELECT/MODIFY and Genie CAN_RUN (`release_prepare`) |
| **Caller** | you in the browser, or the job identity in `release_verify` | | uses the App | CAN_USE on the App (owner in dev; the deploy SP owns it in acc/prd) |

**Deployment vs runtime permissions.** The deploy SP needs rights to create and change resources; the runtime
identity needs rights to read data and call models. Using one principal for both means a compromised App could
redeploy the environment. In production they would be separate: a runtime SP with only what the agent reads and
calls, and the App SP granted directly instead of through secrets. We keep the provisioned shortcut because
the course environment creates one principal per environment.

**No on-behalf-of-user (OBO).** The agent reads public documentation; there is no per-user data to protect.
User identity is used only to own conversations. OBO would require every user to have Lakebase, Genie and
trace rights, for no gain.

**Known risk: the stored secrets expire on 2027-02-01** (`expires_at` in the secrets' metadata). After that
the App can't sign in as the runtime principal until the secrets are rotated. CD itself uses OIDC and stores no
secret.

### Where to find them in the UI

Listing all service principals needs a workspace admin (Settings → Identity and access). Without it:

| To see | Go to |
|---|---|
| The App's service principal | Compute → Apps → `docs-curator-naittou-<env>` → **Authorization** |
| Who can use the schema's data | Catalog → `llmops_<env>` → `naittou_soufiane` → **Permissions** |
| Who can read the two secrets | Catalog → `llmops_<env>` → `naittou_soufiane` → the secret → **Permissions** |
| Who a job runs as | Jobs & Pipelines → the job → Job details → **Run as** |
| Postgres roles in Lakebase | Compute → Lakebase → `lb-llmops-naittou-soufiane` → **Roles** |
| Who can ask the Genie space | Genie → `docs-curator llmops_<env>.naittou_soufiane` → **Share** |
| The deploy SPs' client ids for CD | GitHub → Settings → Secrets and variables → Actions → **Variables** |
| prd approval rule | GitHub → Settings → **Environments** → `prd` |
| OIDC federation policies | Account console → User management → Service principals → the SP → Credentials & secrets (account admins only) |

## 3. Release

```mermaid
flowchart TB
    push["push to main<br/>(or manual run)"] --> acc
    subgraph acc["deploy-environment.yml · target acc · GitHub OIDC as sp-deploy-…-acc"]
        direction TB
        d1["bundle deploy"] --> d2["docs_metadata job<br/>(sitemap → docs_metadata, pages → chunks)"]
        d2 --> d3["docs_synced_tables job<br/>(Lakebase pgvector)"]
        d3 --> d4["release_prepare job<br/>Genie space, memory table, grants,<br/>evaluation gate (18 cases)"]
        d4 --> d5["bundle run docs_agent_app<br/>(start App, deploy source)"]
        d5 --> d6["release_verify job<br/>/responses + /api/chat → 200, linked answer,<br/>trace in UC → stop App"]
        d6 --> d7["always: stop the App"]
    end
    acc --> approval{"prd environment:<br/>required reviewer"}
    approval -->|approved| prd["same steps, target prd<br/>as sp-deploy-…-prd"]
```

- **CI** (`ci.yml`, every PR and push to `main`): `uv sync --locked` (fails if `uv.lock` is stale), the
  pre-commit hooks, pytest.
- **CD** (`cd.yml` → `deploy-environment.yml`): acc on every push to `main` or on demand, then prd once a
  reviewer approves the GitHub `prd` environment. `DATABRICKS_AUTH_TYPE: github-oidc` and the environment's
  `DATABRICKS_CLIENT_ID_<ENV>` variable: GitHub's OIDC token is exchanged for a short-lived Databricks token;
  no Databricks secret is stored in GitHub. `BUNDLE_VAR_git_sha` tags the App's traces with the commit.
- **acc and prd build their own data**: they had only trace tables. The same jobs as dev fill them, so each
  environment is reproducible from the repository.
- **Evaluation gate** (`lecture_5/5.2_evaluation_gate.py`, thresholds in `project_config.yml`): every code check
  ≥ 90 % of the cases it applies to, the judge ≥ 40 % pass. The judge threshold is low on purpose: one run moves
  the judge by about 15 points (lecture 4), so it catches a broken release, not a small regression.
- **The App is stopped at the end of every release** (cost). Production would keep it running.
- **`databricks bundle run docs_agent_app`** starts and deploys the App with the bundle's own command and
  environment, so they are defined once (`resources/docs_agent_app.yml`), not repeated in an SDK call.

## 4. Evidence (dev, 2026-12-01)

| Step | Result |
|---|---|
| `release_prepare` (job run `135081651715380`) | Genie space and memory table exist; App SP granted READ SECRET; runtime SP granted trace tables and Genie |
| Evaluation gate (MLflow run `release-gate-dev-local`) | 18 cases: `cited_urls_retrieved`, `answered_with_source`, `tool_use_matches` 100 %; judge 9/18 pass (50 % ≥ 40 %): **passed** |
| `bundle run docs_agent_app` | App started, source deployed (`Agent ready for dev: tools [search_docs, query_space_…, poll_response_…]`) |
| `release_verify` (job run `237708154396898`) | `/responses` and `/api/chat`: HTTP 200, answers linking docs pages; trace found in UC with `deployment=app` |
| Call from outside (`docs/evidence/lecture_5_app_responses_call.trace.json`, sanitized) | `POST /responses` → **HTTP 200** in 4.4 s, `search_docs` called, `depends_on` answer with YAML |

The trace of that call, as stored in Unity Catalog:

```
invoke_handler  UNKNOWN  OK  3598 ms          ← AgentServer's request span
  docs_curator.chat  AGENT  OK  3597 ms       ← tags: deployment=app, env=dev, package_version=0.0.5, …
    call_llm  LLM  OK  637 ms
    tool:search_docs  TOOL  OK  739 ms
    call_llm  LLM  OK  2219 ms
    add_sources  PARSER  OK  0 ms
```

## 5. Found while deploying

| Finding | Fix |
|---|---|
| The first App deployment failed: the workspace requires `certifi>=2026.10.19`, `uv.lock` had `2026.10.18` | `uv lock --upgrade-package certifi` (2026.11.20) |
| `uv run` installs the default `dev` group (databricks-connect) | `uv run --no-dev start-app` |
| An answer whose YAML had a placeholder host (`https://myworkspace…`) shipped with **no sources**: `add_sources` took the placeholder for a citation | links in code blocks no longer count (`test_links_in_code_blocks_do_not_count_as_sources`), as in lecture 4's link check |
| The SDK version in use can't read UC secret values | REST call (`identity.read_secret`) instead of an SDK upgrade |
| Template `url_for` builds absolute `http://` URLs, which an HTTPS proxy page would block | relative `static/…` paths |

## Not done here

- **Separate runtime SP**: see "Deployment vs runtime permissions".
- **Streaming tokens**: `/responses` streaming returns the whole answer as one event; the agent loop doesn't
  stream.
- **App telemetry, monitoring and alerting**: the architecture's "Monitor" block.
