# Lecture 6: monitoring the agent in production

Lecture 6 builds block 4, "Monitor", of [the architecture](architecture.md). The App of [lecture 5](lecture_5.md)
already writes one MLflow trace per request. Here we score those traces after the fact, turn them into one SQL
row per request (with latency, tokens and an estimated cost), show them on a dashboard, and read the App's own
logs and HTTP metrics next to them.

| Homework | Where |
|---|---|
| Generate App traces and inspect them in MLflow | `lecture_6/6.1_generate_app_traces.py` (job `app_traffic`), section 3 |
| Evaluate production traces, and their price | `lecture_6/6.2_evaluate_production_traces.py`, `docs_curator.monitoring`, the view's `estimated_cost_usd` |
| Build a monitoring dashboard from the live view | `lecture_6/6.3_create_monitoring_view.py`, `resources/monitoring_dashboard.yml` |
| Explore App logs and metrics | `lecture_6/6.4_app_logs_and_metrics.py`, App telemetry export in `resources/docs_agent_app.yml` |

## Manual: run it again

Everything below uses the dev target and the `llmops-course` CLI profile; replace `dev` with `acc` or `prd` to
monitor another environment (CD deploys them). Each step says what you should see.

### 0. Before you start

```bash
cd llmops-naittou-soufiane
git switch feat/lectures-4-6           # or main once merged
uv sync --extra dev --extra ci          # local environment (pytest is in the ci extra)
databricks auth profiles                # llmops-course must say Valid: YES
```

Cost: steps 2–3 run the App (compute while it's up) and ~10 agent requests plus their judge calls (model
tokens). Step 7 stops the App. The course's automation also stops running Apps on its own schedule (it did at
21:01 UTC on 2026-12-01, mid-request), so a stopped App during these steps is expected: start it again.

### 1. Deploy the bundle

```bash
databricks bundle deploy -t dev -p llmops-course
```

You should see `Resources: … created/changed`. This deploys the App (with telemetry export), the jobs
`app_traffic` and `monitoring`, and the dashboard.

### 2. Start the App

```bash
databricks bundle run docs_agent_app -t dev -p llmops-course
```

Ends with `App started successfully` and its URL. If it fails with a `uv.lock` constraint (`certifi>=…`),
run `uv lock --upgrade-package <package>`, deploy again and retry. If the App is new in this environment, run
`databricks bundle run release_prepare -t dev` first: it grants the App's principal its secrets (lecture 5).

### 3. Generate traffic and inspect the traces in MLflow

```bash
databricks bundle run app_traffic -t dev -p llmops-course
```

Sends 10 questions (how-tos, a follow-up, a Genie question, an undocumented feature, an out-of-scope request)
to `/responses`. The job log shows `HTTP 200` and a trace id per question.

Inspect them in the UI: **Experiments → `/llmops/naittou-soufiane-dev` → Traces**. Filter on the tag
`deployment = app`. Open a trace: `invoke_handler` → `docs_curator.chat` → `call_llm`, `tool:search_docs`,
`add_sources`, and `memory_load` / `memory_save` for the follow-up. Tags show `git_sha`, `package_version`,
`env`.

### 4. Evaluate them, refresh the view, query logs and metrics

```bash
databricks bundle run monitoring -t dev -p llmops-course
```

Three tasks: `evaluate_production_traces` → `monitoring_view` → `app_logs_and_metrics`, about 5 minutes.
Wait a minute after step 3 first: the App exports metrics every 30 s and spans arrive a few seconds late.

Back in the trace UI, each scored trace now has **Assessments**: `cited_urls_retrieved`,
`answered_with_source` and, for the judge's sample, `grounded_answer` with its rationale.

### 5. Open the dashboard

**Dashboards → "[dev naittou_soufiane] Docs Curator monitoring (dev)"**, or
`databricks bundle summary -t dev` for its URL. Page **Agent monitoring**: KPIs, traffic and latency per hour,
pass rates, judge verdicts, estimated cost, tool calls, the latest requests. Page **App HTTP**: requests by route
and status class. Use the **Request time** filter at the top.

Viewers query with their own credentials (no embedded credentials), so they need SELECT on the view and tables.

### 6. Explore logs and metrics yourself

Open `lecture_6/6.4_app_logs_and_metrics.py` in the workspace and run it, or query in the SQL editor:

```sql
SELECT time, severity_text, body FROM llmops_dev.naittou_soufiane.app_otel_logs
WHERE service_name = 'docs-curator-naittou-dev' ORDER BY time DESC LIMIT 100;
```

The App's live log stream: **Compute → Apps → `docs-curator-naittou-dev` → Logs**, or
`databricks apps logs docs-curator-naittou-dev -p llmops-course` (only while it runs).

### 7. Stop the App

```bash
databricks apps stop docs-curator-naittou-dev -p llmops-course
```

### Tests and checks

```bash
uv run pytest                                                   # 116 tests, no workspace needed
uvx pre-commit run --files $(git status --porcelain -uall | awk '{print $2}')   # new files too
databricks bundle validate -t dev -p llmops-course              # and -t acc, -t prd
```

## 1. Architecture

```mermaid
flowchart LR
    user["Users, clients<br/>(6.1 app_traffic)"] --> app["App<br/>docs-curator-naittou-&lt;env&gt;"]
    app -->|"MLflow traces<br/>(tags deployment=app, env)"| traces[("llmops_otel_spans<br/>llmops_otel_annotations")]
    app -->|"App telemetry export"| tel[("app_otel_logs<br/>app_otel_metrics<br/>app_otel_spans")]
    traces --> eval["6.2 evaluate<br/>code checks: every trace<br/>judge: sample"]
    eval -->|"feedback on the<br/>original traces"| traces
    traces --> view["6.3 view<br/>docs_curator_monitoring_live<br/>1 row per request"]
    view --> dash["Dashboard<br/>Agent monitoring"]
    tel --> dash2["Dashboard<br/>App HTTP"]
    tel --> logs["6.4 logs and metrics"]

    classDef box fill:#ffffff,stroke:#64748b,color:#0f172a
    class user,app,eval,view,dash,dash2,logs box
```

Two telemetry streams, two questions:

| Stream | Written by | Answers |
|---|---|---|
| MLflow traces (`llmops_otel_*`) | the agent (`docs_curator.tracing`, lecture 4) | what did the agent do: steps, tools, tokens, quality |
| App telemetry (`app_otel_*`) | the platform and our HTTP middleware (`docs_curator.app.http_metrics`) | what did the server do: every HTTP request, status, duration, log line, including requests that never produced a trace |

## 2. Evaluating production traces (`docs_curator.monitoring`)

Production has no reviewed expectations (lecture 4's cases have them). The production scorers read everything
from the trace itself: the question and answer from the `docs_curator.chat` span, the documentation the model
saw from the `tool:*` spans.

| Scorer | On | Passes when | Reuses |
|---|---|---|---|
| `cited_urls_retrieved` | every trace | every link in the answer's prose came from a tool result | lecture 4 code check |
| `answered_with_source` | every trace | not the fallback answer; links a page whenever a tool was called | lecture 4 code check |
| `grounded_answer` | `judge_sample_rate` of traces (dev 1.0, acc/prd 0.1, `project_config.yml`) | every claim and YAML key is supported by the tool results; says so when the docs lack it | lecture 4 judge rubric without expectations, same model |

- **Which traces**: the environment's App traces (`deployment=app`, `env=<env>`) with no `cited_urls_retrieved`
  feedback yet (`pending_traces_sql`), so a rerun only scores new traffic. Traces without a `docs_curator.chat`
  span (cut off) are skipped and stay pending.
- **Sample**: a stable hash of the trace id (`in_judge_sample`), so a rerun judges the same traces.
- **Where results go**: MLflow writes them as assessments on the original traces; the view reads the latest one.

## 3. The live view (`docs_curator_monitoring_live`)

A view, not a copy: each query reads the current spans and feedback. One row per App request:

| Column | From |
|---|---|
| `request_time`, `request_hour`, `request_date` | first span |
| `user_hash`, `conversation_id` | the session `<email>/<conversation>`; **only a 12-character hash of the email** |
| `git_sha`, `package_version` | trace tags |
| `latency_seconds`, `span_count`, `llm_calls`, `search_calls`, `genie_calls`, `tool_calls` | spans |
| `prompt_tokens`, `completion_tokens`, `total_tokens` | `call_llm` span attributes |
| `estimated_cost_usd` | tokens × `token_prices` of `project_config.yml` |
| `has_error`, `error_spans` | spans with status ERROR (failed tool, memory) |
| `is_fallback`, `is_complete`, `answer_chars` | the chat span's answer |
| `cited_urls_retrieved`, `answered_with_source`, `grounded_answer` (1/0/NULL), `grounded_verdict` | latest feedback |

**The price is an estimate.** `system.billing` isn't readable for this user, so `token_prices` holds assumed list
prices (USD 0.15 per million prompt tokens, 0.60 per million completion tokens), marked `source: assumed`. Put
the contract prices there and the view and dashboard follow (the view is recreated by the monitoring job and by
`release_prepare`).

## 4. Results (dev, 2026-12-01)

26 App requests: 16 from lecture 5's tests and 10 from `app_traffic`.

| Metric | Value |
|---|---|
| Scored / judged | 25 / 25 (one request incomplete, see below) |
| `cited_urls_retrieved`, `answered_with_source` | 100 %, 100 % |
| `grounded_answer` | **60 %** (15 pass, 10 fail) |
| Requests with an error span, fallback answers | 0, 0 |
| Latency | mean 9.9 s, max 33.1 s |
| Tokens per request | ~6,200 (one 4-search answer: 31,800) |
| Estimated cost | USD 0.0295 for 26 requests, ~USD 1.1 per 1,000 |
| App HTTP metrics | `/responses` 200 × 9 in the first export window |
| App logs | 465 lines (uvicorn, loguru, proxy access lines) |

What reading the judged traces showed (`docs/evidence/lecture_6_production_trace_judged_fail.trace.json`):

- **Real failures caught.** The file-arrival answer still invents keys (`queue: enabled: true`); the for-each answer
  adds keys no result shows. Lecture 4's hardest cases, now visible in production.
- **Likely false fails.** Four answers to the `depends_on` question failed for using `resources:` and `jobs:`, the
  bundle skeleton every example has, because those words weren't in the retrieved chunks; one rationale even
  claims `depends_on` isn't documented. The strict rubric (decided in lecture 4) treats structural keys like any
  other: in production, where nobody reviews every verdict, that drags the pass rate down. Next: review a sample
  of production verdicts by hand, and tell the judge that the bundle skeleton (`resources`, `jobs`, `tasks`,
  `task_key`) needs no citation.
- **Improvements visible.** The Delta Sharing question now gets "not supported in the docs" (lecture 4's dev-08
  invented resources), and the `run_if` follow-up passes (the `has_code` fix).

**An incomplete request, explained by the logs.** One trace had 3 spans and no answer. The App's logs show the
question's first search at 21:00:27 UTC and then nothing; the App was stopped at 21:01:07 UTC by
`sp-onboarding-llmops`, the course's automation. The trace stayed unscored (nothing to score) and the HTTP metrics
counted 9 of 10 requests. `is_complete` now flags such rows, and the dashboard counts them.

## 5. App telemetry and HTTP metrics

- **Export**: `telemetry_export_destinations` on the App resource writes `app_otel_logs`, `app_otel_metrics` and
  `app_otel_spans` in the environment's schema (`var.catalog` per target).
- **HTTP metrics** (`docs_curator.app.http_metrics`): a delta histogram `app.http.request.duration` with route
  template, method and status, exported every 30 s; active only when the platform sets
  `OTEL_EXPORTER_OTLP_ENDPOINT`. Route templates, never raw paths: conversation ids don't become labels
  (`test_requests_are_counted_by_route_template_and_status`).
- **Logs** hold user content (questions appear in tool-call log lines): treat `app_otel_logs` as sensitive.

## Not done here (decided 2026-12-01)

- **Scheduled evaluation, SQL alerts, health probe**: the monitoring job runs on demand. With the App stopped
  after every release and by the course's automation, a probe would alert on purpose.
- **Real cost from billing**: needs `system.billing` access.
- **Judge calibration on production**: see section 4.
