# Lecture 4: trace, evaluate and explain

Lecture 4 makes the agent of [lecture 3](lecture_3.md) observable and measurable: every question becomes an
MLflow trace stored in Unity Catalog, and a small reviewed set of cases is scored by code checks and a domain
judge whose verdicts are checked against our own. It fills the "MLflow Tracing" box of
[the architecture](architecture.md) and gives the "Monitor" block its scorers.

## 1. Tracing the agent (`docs_curator.tracing`, `lecture_4/4.1_trace_agent.py`)

`agent.chat(question, session_id, request_id, history)` is the request entry point. Each call is one trace:

```mermaid
flowchart TB
    chat["docs_curator.chat · AGENT<br/>inputs: question, session_id, request_id<br/>outputs: answer, tools called"]
    chat --> load["memory_load · MEMORY<br/>messages replayed"]
    chat --> llm1["call_llm · LLM<br/>messages → tool calls<br/>finish_reason, tokens"]
    chat --> tool["tool:search_docs / tool:query_space_… · TOOL<br/>arguments → full result"]
    chat --> llm2["call_llm · LLM<br/>messages → answer"]
    chat --> src["add_sources · PARSER<br/>answer before → after"]
    chat --> save["memory_save · MEMORY<br/>messages saved"]

    classDef span fill:#ffffff,stroke:#64748b,color:#0f172a
    classDef root fill:#0f766e,stroke:#134e4a,color:#ffffff
    class load,llm1,tool,llm2,src,save span
    class chat root
```

| Trace field | Value | Why |
|---|---|---|
| Session (`mlflow.trace.session`) | the conversation's `session_id` | all turns of a conversation together, as in Lakebase memory |
| Client request id | caller's `request_id`, or a new UUID | find the trace of one request from the caller's logs |
| Tags `git_sha`, `package_version` | `GIT_SHA` set by a deployment, else the checkout; `version.txt` | which code produced the answer |
| Tags `env`, `llm_endpoint`, `genie_space_id` | from `project_config.yml` | which configuration |
| Tag `deployment` | `notebook`, `evaluation`, `local`, … | where it ran |

**Errors that don't stop the answer still show.** Memory load/save and tools keep answering when they fail (the
user gets an answer without history, the model gets the tool's error), but their span is marked `ERROR` with the
exception. Before tracing, a session table copied without its `id` default failed every save, and nothing
showed it until a notebook found no stored messages; now the trace shows `memory_save ERROR` on the first turn.

**What we don't trace separately:** the embedding call and SQL inside `search_docs` (one TOOL span covers them;
the tool's own latency is the number that matters), config loading, argument checks.

### Where traces go, and who reads them

`configure_tracing` makes `experiment_path` the active experiment and refuses to run if its traces would go
anywhere but our schema's Unity Catalog tables:

| Environment | Experiment | Trace tables |
|---|---|---|
| dev | `/llmops/naittou-soufiane-dev` | `llmops_dev.naittou_soufiane.llmops_otel_{spans,logs,annotations,metrics}` (views `llmops_trace_unified`, `llmops_trace_metadata`) |
| acc, prd | `/llmops/naittou-soufiane-{acc,prd}` | same names in `llmops_acc`, `llmops_prd` |

**What is recorded:** traces are recorded as they are: questions, the full documentation chunks returned by
`search_docs`, Genie's rows, the answers, and memory counts. The documentation is public; the risk is in the
questions, which may contain names or pasted secrets. We keep the full tool results because the judge and any
later groundedness check need exactly what the model saw. Traces attached to this PR are sanitized
(`sanitize_trace`).

**Who can read them** is decided by Unity Catalog privileges on these tables, not by the experiment. Effective
privileges on `llmops_dev.naittou_soufiane.llmops_otel_spans` (checked 2026-12-01):

| Principal | Privilege | Source |
|---|---|---|
| me (`naittou.soufiane@…`) | ALL PRIVILEGES, MANAGE | schema owner |
| `sp-deploy-naittou-soufiane-dev` | ALL PRIVILEGES | schema grant |
| `sp-monitoring-llmops` | SELECT | table and schema grant |
| `grp-admins-llmops` | ALL PRIVILEGES, MANAGE | catalog |
| **`account users`** | **MANAGE** | **catalog `llmops_dev`** |

The last row is a finding: MANAGE lets any account user grant themselves SELECT, so in practice every account
user can read the dev traces. That is acceptable for public docs and test questions in dev, not for real user
questions. **Intended permissions:** write by the agent's runtime identity only (the app's service principal
once deployed, my user in dev notebooks, the deploy principal for its environment); read by me, the workspace
admins and `sp-monitoring-llmops` (the monitoring job); no catalog-wide MANAGE in acc and
prd. The catalog grant isn't ours to change; it is reported.

## 2. Evaluation cases (`evaluation/cases/dev.yaml`, `holdout.yaml`)

16 reviewed cases, 12 dev and 4 holdout. Each has the question, earlier turns for follow-ups, the tool it
needs, whether the answer must link a page, the pages a good answer would cite, and the expected behavior in
prose, which the judge and the reviewer read.

| Category | Dev | Holdout | What it tests |
|---|---|---|---|
| How-to with YAML | 4 | 1 | grounded YAML, citations |
| How-to | 1 | 0 | facts from one page |
| Catalog (Genie) | 1 | 1 | tool choice; depends on the 2026-12-01 snapshot |
| Follow-up | 1 | 1 | replayed earlier turn |
| Missing evidence | 1 | 1 | saying the docs don't cover it |
| Thin evidence | 1 | 0 | `file_arrival`: key documented, its fields not ([lecture 3](lecture_3.md#still-open-invented-yaml)) |
| Out of scope, greeting, ambiguous | 3 | 0 | no tool, no invented answer, asking or stating assumptions |

Follow-ups replay their earlier turn through `chat(history=…)` instead of Lakebase, so a case doesn't depend on
the memory table's state. The holdout split is run only to assess a finished change.

## 3. Scorers (`docs_curator.evaluation`, `lecture_4/4.2_evaluate_agent.py`)

| Scorer | Kind | Passes when |
|---|---|---|
| `cited_urls_retrieved` | code | every link in the answer appears in a tool result of the turn (search results or Genie rows) |
| `answered_with_source` | code | the answer isn't the fallback answer and links a page when the case expects sources; skipped when `expect_sources` is null |
| `tool_use_matches` | code | the expected tool was called; no tool for greetings and out-of-scope |
| `docs_answer_judge` | LLM judge (`make_judge`) | `pass` / `fail` / `insufficient_evidence`: follows the expected behavior, every claim and YAML key is in the tool results, says so when the docs lack it, cites returned pages |

The judge sees the full tool results in the outputs, so "grounded" means grounded in what the model had, not
in what is true in general. `insufficient_evidence` is for outputs that don't contain enough to verify the
claims, not for questions the docs don't answer (that is judged by "says so").

**Judge model:** the same gateway model as the agent (`course_ops.gateway.chat`, GPT-OSS 120B). It can share the
agent's blind spots, so its verdicts are compared with human ones (section 5).

Every evaluation run logs the agent's tags, the prompt (hash and text), the cases file (hash and copy), the
judge model and `max_iterations`, so two runs can be compared.

## 4. First results: the code checks pass, the judge doesn't

First dev run (12 cases, run `879c084b…`, 2026-12-01):

| Scorer | Result |
|---|---|
| `cited_urls_retrieved` | 12/12 |
| `answered_with_source` | 11/11 (1 skipped) |
| `tool_use_matches` | 12/12 |
| `docs_answer_judge` | 4 pass, 8 fail |

Every answer linked real pages it had retrieved and used the right tool, so the code checks see nothing wrong.
The judge, comparing each answer with the tool results, fails eight. The clearest case a superficial check
passes: dev-08 invents `delta_sharing_shares` and `delta_sharing_recipients` resources with full YAML, cites a
real page, and passes all three code checks. The code checks stay useful as cheap guards (an invented link, a
fallback answer, a greeting that searches), not as a measure of correctness.

## 5. The judge against human review (`evaluation/human_review.yaml`)

We read the twelve answers of the first run against their traces and labelled each pass or fail, with the same
strict rule as the judge: any claim, key or value absent from the turn's tool results fails the answer, even a
side note. Answers change between runs, so the labels name the run they review.

| | |
|---|---|
| Cases | 12 |
| Agreement | 10/12 (83 %) |
| Judge passed, human failed | dev-01: right `depends_on` answer with an invented side note (`outcome: success / skipped`; `outcome` exists only for condition tasks, with `true` / `false`). The judge saw `outcome` in the results and missed that the values were wrong: **a false pass** |
| Judge failed, human passed | dev-02: the judge failed a correct answer for not mentioning "concurrent runs allowed", which **our case** expected and the docs don't say. The case was wrong; it is fixed |

So the disagreements came from both sides: the judge checks keys more readily than values, and a reviewed
case can itself be wrong. Twelve labels are too few to estimate the judge's error rate; they show where to
look. Ambiguous calls we noted: dev-04 (a hedged "e.g. `CAN_USE`" permissions note: fails only under the strict
rule) and dev-12 (an ambiguous question answered under an unstated assumption).

## 6. Investigating failures

Three of the eight failures share one cause, visible in their traces (sanitized copies in `docs/evidence/`):

| Case | Answer | What the TOOL spans show |
|---|---|---|
| dev-07 follow-up "run only if the first one failed" | `depends_on: outcome: failed` (invented) instead of `run_if: AT_LEAST_ONE_FAILED` | 2 searches, both `has_code: true`; the `run_if` values are in "Task settings > Other task settings", `has_code = false`: never returned |
| dev-09 file-arrival trigger | `schedule.on_new_files.volume.volume_path` (invented) | 4 searches, all `has_code: true`; `job.trigger.file_arrival` and its fields are a reference table, `has_code = false`: never returned |
| dev-08 Delta Sharing share and recipient | invented resource types with YAML | 4 searches, all `has_code: true`; nothing in the docs covers it either way, but the model never saw the resources reference that would show it isn't there |

**Responsible step: `tool:search_docs` (retrieval), not the model call.** The model asks for `has_code: true`
whenever a YAML answer is wanted, and `has_code` was a filter: it removed the reference tables, which hold
most configuration keys and their values but no code block. The model then filled the gap with plausible YAML
(the `call_llm` span after the last search). The same search without the filter ranks the right chunk first
(`run_if` table 0.625, next 0.606; `job.trigger` 0.730, next 0.664).

Lecture 3 suspected this ("retrieval hides the reference tables") and also believed the `file_arrival` fields
weren't in our pages: they are, since the resources page update of 2026-11-30. Our dev-09 case had the same
mistake (from a truncated query output) and is corrected; the judge, passing a later answer with those fields,
was right.

**Regression cases** (`known_failure`, dev split): dev-13 "Which values can `run_if` take?" and dev-14 "Which
kinds of triggers can a job in a bundle have?", whose answers are only in reference tables. Unit tests:
`test_has_code_ranks_instead_of_filtering` (tool) and `test_prefer_code_boosts_without_filtering` (SQL).

## 7. One targeted change: `has_code` ranks instead of filtering

`search_docs(has_code=true)` now calls `hybrid_search(prefer_code=True)`: chunks with code get `CODE_BOOST = 0.02`
added to their score and the others are still returned. 0.02 is about the gap between neighbouring results, so
it moves examples ahead of equally relevant prose but not ahead of a clearly better table. The tool description
says so; the prompt and the `has_code` filter of `hybrid_search` (used by the retrieval notebooks) are unchanged.

| Run (2026-12-01) | Dev judge pass | Holdout judge pass |
|---|---|---|
| Before (`baseline`) | 8/14 | 3/4 |
| After (`has-code-boost`) | 7/14 | 3/4 |
| After, repeat (`has-code-boost-r2`) | 7/14 | not rerun |

Per case, over the two runs before (first, baseline) and the two after: dev-07 fail, fail → pass, pass; dev-09
fail, fail → pass, pass; dev-13 (baseline only) pass → pass, pass. Against it: dev-01 pass, pass → fail, fail;
dev-11 pass, pass → fail, fail; dev-14 fail → fail, fail; dev-08 flips in both periods. The traces confirm the mechanism: after the change,
dev-07's search with `has_code: true` returns the `run_if` table first, dev-09's returns `job.trigger.file_arrival`
with its fields, and both answers use them.

The totals don't move, and they shouldn't be read as "no effect": the same code gave different verdicts on
cases the change can't touch (dev-11, a greeting with no tool call, failed twice after the change because the answer
lists what it does without saying hello: the case's "greets back" is stricter than we mean, to be reworded;
dev-04 and dev-08 flipped between the first run and the baseline with identical code). With
14 cases and one run each, ±2 cases is noise. What the change did is visible per case and in the spans; one
cost is visible too: dev-01's search now returned prose instead of a full example, and the model padded its
YAML with cluster keys no result showed. The holdout (4 cases, none hit by the filter problem) is unchanged.

## 8. Other findings

| Finding | Effect | Done |
|---|---|---|
| `cited_urls_retrieved` failed hold-03 for placeholder hosts inside a YAML example (`https://my-dev-workspace…`) | code check false fail | links in code blocks aren't citations any more; regression test |
| dev-14 answers "trigger types" from the `{{job.trigger.type}}` values (Dynamic value references) instead of the `job.trigger` reference | ranking, not the filter: still fails | next: query wording or product_area hints |
| On serverless, the OpenAI client is auto-traced: `Completions` (CHAT_MODEL) and `Embeddings` spans appear under our spans | more spans, embedding vectors stored in traces | export drops vectors; keep in mind for trace volume |
| Memory load + save take ~5.7 s of a 15 s request | a new Lakebase connection and credential per call | next: reuse a connection per request |
| The swallowed Lakebase save error of the workspace migration | would now show as `memory_save ERROR` | `test_failed_memory_save_is_visible_in_the_trace` |
| Two eval runs died in the review step (null expectations, an unquoted colon in YAML) | no results | null expectations left out; the review file is loaded in a test |

## Bundle

| Job | Tasks |
|---|---|
| `job-docs-agent-evaluation-naittou-soufiane-<target>` | `trace_agent` (4.1) → `evaluate_agent` (4.2, `split=dev`; run `split=holdout` and a `label` by hand with `--notebook-params`) |

`trace_agent` hit the libpq SIGABRT noted in lecture 3 once and passed on the automatic retry. Evaluation runs
in the dev experiment: first `879c084b…`, baseline `85d76e2f…` / `8471d546…`, after `accaf219…` / `f8215e38…`,
repeat `64d24f50…`.

## What still fails, and what to test next

- dev-03 (job parameters combined with `base_parameters`), dev-05 (`type: string`, invented file path), dev-12
  (ambiguous question answered under an unstated assumption), dev-14 (wrong page ranked first), dev-01 (padded
  YAML): the model adds keys no result shows. Next: a scorer that parses the answer's YAML and checks each key
  against the tool results (deterministic, run over traces), then a prompt or loop change measured with it.
- Repeat each run 3 times and compare per-case pass rates instead of single verdicts.
- Grow the human review to every case of a run, and label a run after the change.

## Not done here

- **Logging and registering the agent**: it will be deployed as a Databricks App, which doesn't need a model
  version; that's part of "Deploy the agent".
- **Judge alignment** (optimizing the judge on human labels): twelve labels aren't enough.
- **Redaction while recording**: traces are recorded as they are (section 1).
