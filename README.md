# Databricks Docs Curator

An AI assistant that answers questions about **Declarative Automation Bundles** (formerly Databricks Asset Bundles)
and **Lakeflow Jobs** from the Databricks documentation, with YAML that the documentation supports and links to the
pages it used. It is built and operated end to end on Databricks: data pipelines, retrieval in Lakebase, a
tool-calling agent, a chat App, CI/CD across three environments, and production monitoring.

![Docs Curator walk-through: a question in the chat App, the App in Databricks, the monitoring job, the App's MLflow traces and the monitoring dashboard](docs/evidence/lecture_6_demo.webp)

*Walk-through on the dev environment: a question answered in the chat App with its steps, YAML, source pages and
trace id; the App's page in Databricks; the monitoring job; the App's MLflow traces and one trace's spans; the
monitoring dashboard and the App's HTTP metrics. Personal data is masked.*

## What it does

| Question | What happens |
|---|---|
| "How do I make the second task of a job depend on the first one in a bundle?" | Searches the documentation, answers with `depends_on` YAML and links the bundles task page |
| "Which bundles pages were updated most recently?" | Asks a Genie space over the page catalog and lists pages with their update dates |
| "And how do I make it run only if the first one failed?" | Resolves "it" from the conversation (Lakebase memory) and answers with `run_if` |
| A feature the documentation doesn't cover | Says the documentation doesn't cover it, instead of inventing configuration |
| An unrelated request | Declines and states its scope |

The knowledge base is 50 pages of docs.databricks.com (39 on bundles, 11 on jobs), split into 823 sections.

## How it works

```mermaid
flowchart LR
    subgraph data["Data"]
        sitemap["docs.databricks.com<br/>sitemap + pages"] --> meta[("docs_metadata")]
        sitemap --> chunks[("docs_chunks<br/>+ embeddings")]
        chunks --> pg[("Lakebase pgvector<br/>synced table")]
    end
    subgraph agent["Agent"]
        llm["Chat model<br/>(AI Gateway)"] <--> search["search_docs<br/>hybrid search"]
        llm <--> genie["Genie MCP<br/>page catalog"]
        llm <--> memory[("Lakebase<br/>session memory")]
    end
    subgraph serve["App"]
        ui["Chat UI<br/>(MVC)"] --> api["Responses API"]
    end
    pg --> search
    meta --> genie
    api --> llm
    llm -->|traces| uc[("UC trace tables")]
    uc --> mon["Evaluation, live view,<br/>dashboard"]
```

| Block | Implementation | Details |
|---|---|---|
| Docs ingestion | Sitemap → `docs_metadata` (Delta); pages parsed with `ai_parse_document`, chunked by section, embedded with GTE Large | [Lecture 1](docs/lecture_1.md), [lecture 2](docs/lecture_2.md) |
| Retrieval | Lakebase synced table with pgvector; hybrid ranking (0.7 cosine, 0.3 full-text); product-area filter; code-example preference | [Lecture 2](docs/lecture_2.md), [lecture 4](docs/lecture_4.md#7-one-targeted-change-has_code-ranks-instead-of-filtering) |
| Agent | Chat-completions tool loop (at most 6 model calls) over `search_docs` and Genie's managed MCP tools; sources added in code; last 5 turns replayed from Lakebase | [Lecture 3](docs/lecture_3.md) |
| Tracing | One MLflow trace per question in Unity Catalog, with a span per memory access, model call, tool call and the sources step; session, request id, version and environment tags | [Lecture 4](docs/lecture_4.md) |
| Evaluation | 18 reviewed cases (14 dev, 4 holdout); code checks for cited links, sources and tool choice; a groundedness judge checked against human labels | [Lecture 4](docs/lecture_4.md) |
| App | MLflow AgentServer serving the Responses API, plus a chat UI organized as model, view and controller; conversations owned by the signed-in user | [Lecture 5](docs/lecture_5.md) |
| Release | GitHub Actions: CI with pre-commit and pytest; CD with OIDC to acc on each merge, then prd after approval; an evaluation gate before the App is deployed | [Lecture 5](docs/lecture_5.md#3-release) |
| Monitoring | Production traces scored after the fact (code checks on all, judge on a sample); one SQL row per request with latency, tokens and estimated cost; a dashboard next to the App's own logs and HTTP metrics | [Lecture 6](docs/lecture_6.md) |

## Results so far

| Measure | Value | Source |
|---|---|---|
| Release gate on dev | Code checks 100 %, judge 9/18 pass (floor 40 %) | 2026-12-01, [lecture 5](docs/lecture_5.md#4-evidence-dev-2026-12-01) |
| Judge against human labels | 10 of 12 agree | [Lecture 4](docs/lecture_4.md#5-the-judge-against-human-review-evaluationhuman_reviewyaml) |
| Production traffic on dev | 26 requests: links from retrieved pages 100 %, grounded 60 %, no errors, mean latency 9.9 s | [Lecture 6](docs/lecture_6.md#4-results-dev-2026-12-01) |
| Estimated cost | About USD 1.1 per 1,000 requests (assumed token prices) | [Lecture 6](docs/lecture_6.md#3-the-live-view-docs_curator_monitoring_live) |

The open quality issue is invented configuration keys when the retrieved sections don't show the exact YAML; the
production judge is also stricter than intended on the bundle skeleton (`resources:`, `jobs:`). Both are tracked
in [lecture 6](docs/lecture_6.md#4-results-dev-2026-12-01).

## Environments

| | dev | acc | prd |
|---|---|---|---|
| Unity Catalog schema | `llmops_dev.naittou_soufiane` | `llmops_acc.naittou_soufiane` | `llmops_prd.naittou_soufiane` |
| App | `docs-curator-naittou-dev` | `docs-curator-naittou-acc` | `docs-curator-naittou-prd` |
| MLflow experiment | `/llmops/naittou-soufiane-dev` | `/llmops/naittou-soufiane-acc` | `/llmops/naittou-soufiane-prd` |
| Deployed by | a developer, from a laptop | CD on each merge to `main` | CD after approval |
| Judge sample in production | 100 % | 10 % | 10 % |

Shared by all three: SQL warehouse `e4a4b5da25b0a0da`, Lakebase project `lb-llmops-naittou-soufiane` (0.5–2 CU,
suspended after five idle minutes; each environment uses its own Postgres schemas), usage policy
`674b84ab-63b9-3f87-817d-7ba554be0a99`. The chat model is the AI Gateway service `course_ops.gateway.chat`
(GPT-OSS 120B); embeddings come from the `databricks-gte-large-en` endpoint (GTE Large, 1,024 dimensions), because
`ai_query` doesn't support custom gateway model services yet. All identifiers live in `project_config.yml`.

Each environment has a deploy service principal (`sp-deploy-naittou-soufiane-<env>`), which CD signs in as
through GitHub OIDC and which also runs the agent; each App has its own principal that only reads two Unity Catalog
secrets. [Lecture 5](docs/lecture_5.md#2-identities) explains the identities and where to find them in the UI.

## Repository layout

| Path | Contents |
|---|---|
| `src/docs_curator/` | The package: ingestion and chunking, Lakebase search, tools, agent, memory, tracing, evaluation, monitoring |
| `src/docs_curator/app/` | The Databricks App: server, Responses API adapter, model (`ChatService`), views, controllers, HTTP metrics |
| `lecture_1/` … `lecture_6/` | Databricks notebooks for each stage, run by the bundle's jobs |
| `resources/` | Bundle resources: data jobs, release jobs, monitoring job, the App, the dashboard |
| `evaluation/` | Reviewed evaluation cases (`cases/dev.yaml`, `cases/holdout.yaml`) and the human review of a judge run |
| `tests/` | 116 unit tests, runnable without a workspace |
| `docs/` | Use case, architecture, one document per stage, and sanitized evidence (`docs/evidence/`) |
| `.github/workflows/` | `ci.yml` (pre-commit, pytest, locked dependencies), `cd.yml` and `deploy-environment.yml` (acc → prd) |
| `databricks.yml`, `project_config.yml` | Bundle targets (dev, acc, prd) and the settings of each environment |

## Development

The package uses Python 3.12 with dependencies locked by uv. Local checks and a deployment to dev:

```bash
uv sync --extra dev --extra ci          # environment, including pytest
uv run pytest                           # unit tests
uvx pre-commit run --all-files          # hygiene and ruff, as in CI
databricks bundle deploy -t dev         # deploy jobs, App and dashboard to dev
```

Running the App, generating traffic and reading the monitoring is described step by step in
[the lecture 6 manual](docs/lecture_6.md#manual-run-it-again).

## Documentation

- [Use case](docs/use_case.md): users, data, example interactions, MVP scope
- [Architecture](docs/architecture.md): target system and its blocks
- [Lecture 1](docs/lecture_1.md): docs metadata ingestion, bundle job, model service experiments
- [Lecture 2](docs/lecture_2.md): page parsing, chunking strategies, Lakebase pgvector search
- [Lecture 3](docs/lecture_3.md): agent tools (search_docs, Genie MCP), orchestration, Lakebase session memory
- [Lecture 4](docs/lecture_4.md): tracing to Unity Catalog, reviewed evaluation cases, code checks and judge, failure analysis
- [Lecture 5](docs/lecture_5.md): the agent as a Databricks App, identities and permissions, CI/CD with OIDC
- [Lecture 6](docs/lecture_6.md): production monitoring, the live view and dashboard, App logs and metrics
