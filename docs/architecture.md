# Architecture

The Docs Curator answers questions about Declarative Automation Bundles (formerly Databricks Asset Bundles)
and Lakeflow Jobs, citing the documentation pages it used. The diagram shows the target system.

```mermaid
flowchart LR
    subgraph prepare["1 · Prepare data — Lakeflow job, scheduled"]
        direction TB
        meta["Get docs metadata<br/>(docs sitemap + page heads)"]
        store[("docs_metadata<br/>Delta table")]
        genie["Managed MCP<br/>Genie space"]
        pages["Process doc pages<br/>(HTML to docs_files volume)"]
        parse["Parse HTML<br/>(doc_pages)"]
        parsed[("parsed_docs<br/>Delta table")]
        chunks[("docs_chunks<br/>Delta table + embeddings")]
        vs[("Lakebase pgvector<br/>(Synced Table)")]
        meta -->|writes| store -->|exposes| genie
        meta -->|doc ids| pages -->|docs| parse -->|writes| parsed -->|chunks| chunks -->|syncs| vs
    end

    subgraph agent["Agent — Databricks app or model serving endpoint"]
        direction TB
        tools["Tools<br/>search_docs · Genie MCP"]
        gateway["AI Gateway<br/>course_ops.gateway.chat"]
        memory[("Memory · Lakebase")]
        tracing["MLflow Tracing"]
        tools -->|tool calls| gateway -->|memory| memory -->|traces| tracing
    end

    subgraph deploy["2 · Deploy the agent — Lakeflow job, on demand"]
        direction TB
        log["Log agent in MLflow<br/>& register in UC"] -->|then| ship["Deploy"]
    end

    subgraph endpoint["3 · Call the endpoint — Databricks app"]
        app["Chat UI"]
    end

    subgraph monitor["4 · Monitor — Lakeflow job, scheduled"]
        direction TB
        inference[("Inference tables")]
        synced[("Synced table:<br/>MLflow traces")]
        evaluate["Combine sources,<br/>run evaluation"]
        dashboard["Create / update<br/>dashboard"]
        inference -->|reads| evaluate
        synced -->|reads| evaluate
        evaluate -->|updates| dashboard
    end

    genie -. MCP tools .-> tools
    vs -. search_docs<br/>custom tool .-> tools
    ship -->|deploys| agent
    app -->|calls| agent
    tracing -->|writes traces| synced

    %% Explicit fill + text colors so the diagram reads the same in light and dark themes.
    classDef box fill:#ffffff,stroke:#64748b,stroke-width:1px,color:#0f172a
    classDef mcp fill:#ffffff,stroke:#dc2626,stroke-width:2px,color:#b91c1c
    classDef lecture1 fill:#1d4ed8,stroke:#1e3a8a,stroke-width:2px,color:#ffffff
    classDef lecture2 fill:#7c3aed,stroke:#4c1d95,stroke-width:2px,color:#ffffff
    classDef lecture3 fill:#0f766e,stroke:#134e4a,stroke-width:2px,color:#ffffff
    class tracing,log,ship,app,inference,synced,evaluate,dashboard box
    class genie mcp
    class tools,memory lecture3
    class meta,store,gateway lecture1
    class pages,parse,parsed,chunks,vs lecture2

    style prepare fill:#ecfdf5,stroke:#059669,stroke-width:2px,stroke-dasharray:5 5,color:#065f46
    style monitor fill:#ecfdf5,stroke:#059669,stroke-width:2px,stroke-dasharray:5 5,color:#065f46
    style deploy fill:#fefce8,stroke:#ca8a04,stroke-width:2px,stroke-dasharray:5 5,color:#713f12
    style agent fill:#f8fafc,stroke:#94a3b8,stroke-width:2px,stroke-dasharray:5 5,color:#334155
    style endpoint fill:#f8fafc,stroke:#94a3b8,stroke-width:2px,stroke-dasharray:5 5,color:#334155
```

## How the diagram reads

The system is five groups. Data flows from the scheduled preparation job into stores the agent can query.
The agent is deployed by an on-demand job and called from an app, and a scheduled monitoring job evaluates
what the agent did.

### 1 · Prepare data (Lakeflow job, scheduled)

This job builds the knowledge base, in two branches that start from the same list of pages.

- **Get docs metadata → `docs_metadata` → Genie space.** The job reads the docs.databricks.com sitemap,
  keeps the Declarative Automation Bundles and Lakeflow Jobs pages, and stores one row per page: title,
  description, breadcrumb, URL and last-updated date. A Genie space exposes this table through a managed MCP
  server, so the agent can answer structured questions such as "which bundles pages changed this month?"
- **Process doc pages → parse HTML → `parsed_docs` → `docs_chunks` → Lakebase pgvector.** Using the page ids
  from the metadata table, the job saves each new or updated page to the `docs_files` volume, parses its article
  into elements (`parsed_docs`), and writes embedded section chunks to `docs_chunks`. A Lakebase Synced Table
  copies the chunks into Postgres, where pgvector serves semantic, filtered and hybrid search. The agent
  calls it through `search_docs`, a custom function tool: no managed MCP server serves Lakebase pgvector.

### Agent (Databricks app or model serving endpoint)

The agent answers a question in a loop:

- **Tools**: `search_docs` (custom function over Lakebase pgvector) fetches matching chunks; the Genie space's
  managed MCP tools answer questions about the page catalog (dotted arrows). See [lecture 3](lecture_3.md).
- **AI Gateway**: the chat model (`course_ops.gateway.chat`) reasons over the retrieved context and decides
  whether to call another tool or answer, citing page URLs.
- **Memory · Lakebase**: stores each turn by session id and replays the last turns on the next request.
- **MLflow Tracing**: records every question as one trace (memory, model calls, tool calls, sources; latency,
  tokens, errors) with session, request id and version tags, in Unity Catalog tables of the environment's
  schema. A reviewed case set, code checks and a domain judge evaluate the agent from these traces. See
  [lecture 4](lecture_4.md).

### 2 · Deploy the agent (Lakeflow job, on demand)

CD (GitHub Actions, OIDC) deploys the bundle per environment, builds its data, gates the release on the
evaluation of the reviewed cases, and starts the agent as a Databricks App: acc on every merge, prd after
approval. No model registration: the App runs the source. See [lecture 5](lecture_5.md).

### 3 · Call the endpoint (Databricks app)

The chat interface users type into, served by the same App (model, view, controller): it sends each question
to the agent and shows the answer with its steps, source links and trace id.

### 4 · Monitor (Lakeflow job, scheduled)

The monitoring job reads the App's MLflow traces in Unity Catalog, scores new ones (code checks on every trace,
a groundedness judge on a sample), and a live view turns each request into one row: latency, tools, tokens,
estimated cost, errors and scores. A dashboard shows it next to the App's own HTTP metrics and logs, so quality
or cost regressions show up without anyone watching the App. See [lecture 6](lecture_6.md).

### Colour key

| Style | Meaning |
|---|---|
| Solid blue node | Built in lecture 1 |
| Solid purple node | Built in lecture 2 |
| Solid teal node | Built in lecture 3 |
| Red border | Managed MCP server |
| Green group | Scheduled job, runs unattended |
| Yellow group | On-demand job, human-operated |
| Grey group | Platform service: serving, app, storage |

## Design decision: parsing HTML instead of `ai_parse_document`

`ai_parse_document` reads PDF, image and Office files, not HTML. The pages are parsed in Python
(`docs_curator.doc_pages`) from their markup instead of being rendered to PDF first:

- **Code stays exact.** Each highlighted line of a code block is a source line, so YAML keeps its
  indentation; a PDF layout can reflow it. On a 3-page probe, all 12 YAML snippets loaded as valid YAML.
- **Deterministic and free.** The same HTML always gives the same elements, with no per-page cost and
  no headless browser in the job environment.
- **Images** are almost all UI screenshots whose steps the text already gives (80 content images on 17 of
  50 pages, all with alt text). They are kept as their alt text and URL. `ai_parse_document` accepts PNG
  and JPG, so a diagram can still be described on its own if evaluation shows a gap.
- **Risk: a docs site redesign.** Fixture tests cover the markup quirks, the parser falls back to
  `<article>`, and a page that yields no heading fails the job instead of producing empty chunks.

Databricks AI Search is out of scope: Lakebase pgvector serves retrieval.
