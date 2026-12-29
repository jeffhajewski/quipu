# API

See [../SPEC.md](../SPEC.md) for the full design. This file tracks implemented public behavior.

## Methods

The daemon dispatches twenty-five public JSON-RPC methods (`Runtime.dispatch`)
wrapped by the TypeScript SDK (`@quipu/memory`), Python SDK (`quipu-memory`),
and MCP server (`quipu-mcp`), alongside six operational job-runner methods and
internal Quipu Studio dashboard endpoints.

| Method | Does | Described in |
| --- | --- | --- |
| `system.health` | reports the backend, LatticeDB version, capabilities, and worker states | [how-it-works.md](how-it-works.md#orientation) |
| `system.verify` | verifies schema, provenance, temporal slots, forgetting tombstones, streams, and leaks | [architecture.md](architecture.md#cli-and-schema) |
| `memory.remember` | stores and indexes messages, `toolCalls`, and `observations`; attributes conversational follow-up rewards | [how-it-works.md](how-it-works.md#memoryremember-synchronous), [Bayesian Synaptic Plasticity](#bayesian-synaptic-plasticity) |
| `memory.retrieve` | builds a scoped, budget-packed context packet and prompt | [Retrieval V0](#retrieval-v0) |
| `memory.answer` | builds the same context and has a reader synthesize a grounded answer | [providers.md](providers.md#memoryanswer-reader), [algorithms.md](algorithms.md#answering) |
| `memory.search` | ranked lexical, vector, hybrid, or graph search over raw and derived memory | [Search V0](#search-v0) |
| `memory.inspect` | inspects one node with its provenance, dependents, and audit events | [Inspection V0](#inspection-v0) |
| `memory.forget` | dry-runs or tombstones nodes, derived dependents, and incident `SYNAPSE` edges | [Forgetting V0](#forgetting-v0) |
| `memory.feedback` | records retrieval ratings/corrections and updates node utility + pairwise `SYNAPSE` posteriors | [Bayesian Synaptic Plasticity](#bayesian-synaptic-plasticity) |
| `memory.core.get` | reads the core memory blocks of a scope | [data-model.md](data-model.md#deterministic-derived-memory) (`Core`) |
| `memory.core.update` | writes, appends, or replaces a core memory block | [data-model.md](data-model.md#deterministic-derived-memory) (`Core`) |
| `memory.core.consolidate` | deterministically compiles a core block from a scope's live memories | [Core Consolidation](#core-consolidation) |
| `memory.sleep.run` | runs multi-wave sleep-time rumination, contradiction resolution, playbook compilation, Leiden community synthesis, synaptic decay, and optional `metathink` | [Cognitive & Speculative Methods](#cognitive--speculative-methods) |
| `memory.metathink.run` | runs second-order retrieval autopsy (`searchCues`), abstraction hygiene (`scope_qualified`), and `Inquiry` ("Lines of Thought") synthesis | [Cognitive & Speculative Methods](#cognitive--speculative-methods) |
| `memory.world.sync` | audits workspace file/git state against anchored beliefs and flags drifted claims as `state: "suspect"` | [Cognitive & Speculative Methods](#cognitive--speculative-methods) |
| `memory.aggregate` | runs exhaustive set-level, slot, and quantitative aggregation over scoped memories | [Cognitive & Speculative Methods](#cognitive--speculative-methods) |
| `memory.cartridge.export` | exports a scope-filtered portable `.lattice` knowledge cartridge | [Cognitive & Speculative Methods](#cognitive--speculative-methods) |
| `memory.cartridge.list` | lists read-only `.lattice` knowledge cartridges mounted via `--mount` | [Cognitive & Speculative Methods](#cognitive--speculative-methods) |
| `memory.preflight` | sub-5ms pre-action guardrail check returning landmines, dead-ends, playbooks, wakeups, and contradictions | [Cognitive & Speculative Methods](#cognitive--speculative-methods) |
| `memory.zoom` | multi-resolution provenance drill-down (`depth: 1..3`) from abstract memories to raw evidence | [Cognitive & Speculative Methods](#cognitive--speculative-methods) |
| `memory.branch.create` | creates an instant Copy-on-Write speculative memory branch | [Cognitive & Speculative Methods](#cognitive--speculative-methods) |
| `memory.branch.list` | lists speculative branches (optionally filtered by `status`: `active`, `merged`, `aborted`) | [Cognitive & Speculative Methods](#cognitive--speculative-methods) |
| `memory.branch.diff` | inspects node and edge deltas between a speculative branch and `main` | [Cognitive & Speculative Methods](#cognitive--speculative-methods) |
| `memory.branch.merge` | atomically merges a speculative branch into `main` with slot conflict reconciliation | [Cognitive & Speculative Methods](#cognitive--speculative-methods) |
| `memory.branch.abort` | discards a speculative branch, optionally distilling a falsified `Hypothesis` onto `main` | [Cognitive & Speculative Methods](#cognitive--speculative-methods) |
| `memory.extract.run` | runs pending `extract` jobs | [Operational methods](#operational-methods) |
| `memory.consolidate.run` | runs pending `consolidate` jobs | [Operational methods](#operational-methods) |
| `memory.summaries.run` | runs pending `summary` jobs | [Operational methods](#operational-methods) |
| `memory.patterns.run` | runs pending `pattern` jobs | [Operational methods](#operational-methods) |
| `memory.cognition.run` | runs higher-order cognitive induction (`auto`, `llm_only`, or `deterministic`) | [Operational methods](#operational-methods) |
| `memory.entityResolve.run` | runs pending `entity_resolve` jobs | [Operational methods](#operational-methods) |

The dispatcher's error responses carry one of three string codes:
`invalid_request` (a missing or malformed parameter), `not_found` (an
unknown method or qid) and `provider_error` (a job runner was called with no
usable provider).

### Operational methods

The five `*.run` methods are what `quipu jobs run
extract|consolidate|summaries|patterns|entity-resolve` calls. Each leases
the pending jobs of its kind, runs them and returns when they are done, so a
caller that holds a daemon open (the eval harness) can run the background
work at a moment of its choosing instead of with `--background on`. In a
daemon whose background worker has a batch in flight, the batch is finished
first. What each job does is in
[how-it-works.md](how-it-works.md#the-background-work-in-the-order-the-worker-runs-it).

Parameters, all optional: `owner` (the lease owner, a label), `limit` (jobs
to lease, default 100,000) and, for `memory.extract.run` and
`memory.consolidate.run`, `concurrency` (provider calls at once, default 8).
Every result has `leasedCount`, `succeededCount`, `failedCount` and
`lastError`. The model-backed four add `provider`, `model`, `promptVersion`,
`calls` and `counts`, and:

| Method | Also returns |
| --- | --- |
| `memory.extract.run` | `materializedCount`, `jsonRetries`, `sourceMessages`, `assertionsWritten`, `recallMessages`, `recallAssertions` |
| `memory.consolidate.run` | `claims`, `earlier`, `updatesWritten` |
| `memory.summaries.run` | `scopes` |
| `memory.patterns.run` | `scopes` |
| `memory.cognition.run` | `mode`, `scopesProcessed`, `mechanismsWritten`, `hypothesesWritten`, `prospectiveLinksWritten`, `rulesWritten`, `rulesSuperseded`, `retiredCount` |
| `memory.entityResolve.run` | `materializedCount` |

The extract, consolidate and summary runners answer `provider_error` when no
extract provider is configured, and the pattern runner when neither a
pattern provider nor an extract provider is.

## Core Consolidation

`memory.core.consolidate` (wrapped as `Quipu.core_consolidate` in Python,
`Quipu.coreConsolidate` in TypeScript, and `quipu_core_consolidate` in MCP)
takes optional `scope`, `blockKey` (default `project_summary`), and `limit`
(default 50, minimum 1), compiles a `Core` block from up to `limit` live
memories of the scope, oldest first, and returns `blockQid`, `blockKey`,
`status` (`stored` or `updated`), and `sourceCount`. The block has a
`COMPILED_FROM` edge to each source, so forgetting a source contaminates and
forgets the block. It makes no model call.

## MCP Adapter

`mcp/src/server.mjs` (`quipu-mcp`) exposes all twenty-five public methods as MCP
tools (`quipu_health`, `quipu_verify`, `quipu_remember`, `quipu_retrieve`,
`quipu_answer`, `quipu_search`, `quipu_inspect`, `quipu_forget`,
`quipu_feedback`, `quipu_core_get`, `quipu_core_update`,
`quipu_core_consolidate`, `quipu_sleep`, `quipu_metathink_run`,
`quipu_world_sync`, `quipu_aggregate`, `quipu_cartridge_export`,
`quipu_cartridge_list`, `quipu_preflight`, `quipu_zoom`,
`quipu_branch_create`, `quipu_branch_list`, `quipu_branch_diff`,
`quipu_branch_merge`, `quipu_branch_abort`) along with turn-0 working-memory
resources, automatic workspace scoping, and LatticeDB 0.24.0 daemon flag
passthrough (`--mount` / `QUIPU_MOUNTS`, `--workspace-root` /
`QUIPU_WORKSPACE_ROOT`):

- **Default & git auto-scoping:** At CLI startup, `quipu-mcp` resolves a default
  scope from `--project` / `--user` / `--tenant` / `--agent` flags,
  `QUIPU_PROJECT_ID` / `QUIPU_USER_ID` / `QUIPU_TENANT_ID` / `QUIPU_AGENT_ID`
  environment variables, and—unless `QUIPU_MCP_AUTO_SCOPE=off` or
  `--auto-scope off` is set—the current workspace git repository as
  `projectId: "repo:<normalized-origin-or-basename>"`. Default scope fields are
  merged into `quipu_remember`, `quipu_retrieve`, `quipu_answer`,
  `quipu_search`, `quipu_core_get`, `quipu_core_update`,
  `quipu_core_consolidate`, `quipu_sleep`, `quipu_preflight`, and
  `quipu_branch_abort` whenever omitted by the caller (`scope` is optional on
  all three `quipu_core_*` tools), without clobbering explicit caller scope
  fields.
- **Automatic synaptic retrieval logging:** When an MCP client passes
  `sessionId` to `quipu_retrieve` or `quipu_answer`, `quipu-mcp` defaults
  `options.logRetrieval: true` (unless explicitly overridden) so subsequent
  `quipu_remember` turns with the same `sessionId` automatically trigger
  implicit Bayesian synaptic attribution.
- **LatticeDB 0.24.0 env & CLI passthrough:** `quipu-mcp` forwards
  `QUIPU_EMBEDDING_PROVIDER=local` (`--embedding-provider`),
  `QUIPU_RERANKER_URL=local` (`--reranker-url`), and `QUIPU_ENCRYPTION_KEY`
  (`--encryption-key`) directly to the spawned `quipu serve-stdio` process.
- **Live dynamic resources & templates:** Alongside static documentation
  resources, `resources/list` and `resources/read` serve `quipu://health`
  (`system.health`), `quipu://core/project` (`project_summary` in default
  scope), and `quipu://core/user` (`user_preferences` in user-only or default
  scope). `resources/templates/list` advertises `quipu://core/{blockKey}`, and
  `resources/read` resolves any `quipu://core/<blockKey>` URI (URL-decoded) via
  `memory.core.get`.
- **Proactive `initialize` instructions:** The MCP `initialize` response
  includes `instructions` guiding host agents to read `quipu://core/project` and
  `quipu_retrieve` at task start (passing a consistent `sessionId` and setting
  `options.thinkingMode` to `"continuation"`, `"expansive"`, `"auto"`, or
  `"convergent"`), run `quipu_preflight` before risky actions, store
  decisions/preferences/fixes via `quipu_remember`, consolidate via
  `quipu_sleep`, and record utility ratings via `quipu_feedback`.

## Retrieval V0

`memory.retrieve` returns both a rendered prompt and a structured context packet. The in-memory core currently supports:

- `needs` filtering for `core`, `current_facts`, `preferences`, `procedural`, `recent_episodes`, and `raw`.
- `sessionId` (optional string on `memory.retrieve` and `memory.answer`) to tag logged `Retrieval` nodes with the active conversation session so subsequent `memory.remember` turns attribute implicit conversational rewards to co-retrieved memories.
- `budgetTokens` truncation with `token_budget_truncated` warnings.
- `time.validAt` for temporal facts and procedures.
- `time.eventWindowStart` / `time.eventWindowEnd` (and SDK/MCP convenience aliases `time.eventStart` / `time.eventEnd`) for timestamped raw and derived memories.
- `options.includeEvidence` (default `true`) and `options.includeDebug` or `options.logTrace` to include a retrieval trace with candidate, kept, and dropped counts.
- `options.logRetrieval` and `options.logAudit` (both default `true`, or `false` automatically on `readOnly` SDK clients and `--read-only` Studio snapshots) to control `Retrieval` node persistence and audit stream logging.
- `options.rerank` (default `true`) and `options.rerankCandidates` (default 50)
  for the optional cross-encoder reranker (HTTP `/rerank` or LatticeDB 0.24.0
  built-in `--reranker-url local`). Both are ignored when no reranker is
  configured. With one configured, the trace gains a `rerank` block and a
  failed call adds the `rerank_failed` warning. See
  [providers.md](providers.md#reranker).
- Optional `mode` values `fts`, `vector`, `hybrid`, and `graph`. Retrieval
  defaults to lexical search unless the active storage backend advertises a
  non-hash embedding model, in which case it defaults to hybrid search.
- `options.queryExpansion` (`off` by default, `rules`, or `llm`) runs
  candidate generation for the query and for sub-queries split from it, then
  fuses the lists, so both sides of "which came first, X or Y?" reach the
  budget. `rules` is deterministic; `llm` sends only the question to the
  expansion provider and falls back to the query alone with the
  `query_expansion_failed` warning. `memory.answer` accepts it too. The trace
  and `answerTrace` gain a `queryExpansion` block. See
  [algorithms.md](algorithms.md#query-expansion).
- `options.thinkingMode` (`auto` by default, `convergent`, `continuation`,
  `expansive`, or `aggregative`; also accepted at top-level in the
  TypeScript/Python SDKs and MCP tools), accepted by both `memory.retrieve` and
  `memory.answer`, selects the cognitive retrieval mode:
  - `auto` classifies the query intent automatically and routes to the matching
    cognitive strategy without manual tuning.
  - `convergent` optimizes for high-precision facts, constraints, and
    procedures.
  - `continuation` reconstructs the active reasoning frontier, open or falsified
    hypotheses, open `inquiry` Lines of Thought, prospective clues, and recent
    execution trajectory (`observation` and `tool` items).
  - `expansive` surfaces cross-domain structural analogies, bridges distinct
    topic clusters, surfaces open `inquiry` Lines of Thought, and reserves
    budget for boundary anomalies and counter-constraints.
  - `aggregative` gathers exhaustive set-level and multi-slot enumerations across
    the scope rather than top-k needle truncation.
  - Cognitive retrieval can surface derived cognitive item types `mechanism`,
    `hypothesis`, `causal_rule`, `playbook`, `contradiction`, and `inquiry`
    (alongside `pattern`, `observation`, and `tool`), and `context.patterns` may
    carry multiple pattern or cognitive items in `continuation` and `expansive`
    modes.
- `options.cacheLayout` (`"single"` or prefix-stable `"two_tier"`),
  `options.salienceThreshold` (`0..1`), and `options.twoHop` (`boolean`) allow
  host runtimes and `quipu hook` integrations to preserve KV-cache prefixes,
  gate low-salience prompt injections, and control 2-hop graph bridge expansion.

The prompt is assembled from the structured context sections, so callers that need typed memory should use `result.context` and callers that need direct model input can use `result.prompt`. Derived memory renders in its own sections with state and validity dates. Raw evidence is grouped by session in chronological order, with dated session headers and `[qid] speaker: text` lines. When `time.validAt` is set, the prompt starts with `Current date: YYYY-MM-DD (Weekday)`. See [algorithms.md](algorithms.md#context-rendering).

`memory.answer` accepts the same retrieval fields, runs the same scoped context
assembly, and returns `answer`, `provider`, optional `model`, `items`, `context`,
`confidence`, warnings, and optional trace output. When `options.includeDebug`
is true, the response also includes `prompt`, the exact memory context string
sent to the reader. Otherwise `prompt` is `null`. When `options.includeDebug`
or `options.logTrace` is true, answer responses also include `answerTrace`:
the answer path (`llm_reader`, `deterministic_fallback`, or `abstain`),
answerability, support qids, `supportValid`, candidate answers, raw provider
text when present, normalized answer, and validation status.

There is one answer path. With an answer provider configured, every non-empty
context goes to the reader along with the question date. With no retrieved
items, the answer is `[abstain]` and no provider is called. With no provider,
a deterministic fallback returns the top current derived fact's value, or else
the top raw evidence text. Reader support qids are checked against the
retrieved items. Unknown qids are dropped and set `supportValid: false` with an
`invalid_support` warning, but the reader's answer is kept. An honest
`answerable: false` answer is also kept. `confidence` comes from the reader's
value, clamped to `[0, 1]`.

`options.abstainIfWeak` is supported on `memory.answer`. The default is
backward-compatible (`false`). When set to `true`, unanswerable, unsupported, or
unparseable answers return exactly `[abstain]`. Reader prompt, JSON mode, and
provider wire formats are documented in
[providers.md](providers.md#memoryanswer-reader).

Two more `memory.answer` options default to `false`:

- `options.readerReasoning` asks the reader to review the evidence in a
  `reasoning` field before answering. The review is returned as
  `answerTrace.reasoning`, never in `answer`.
- `options.temporalHints` appends each session header's offset from
  `time.validAt` (`, 10 days ago`). `memory.retrieve` accepts it too. See
  [algorithms.md](algorithms.md#temporal-hints).

`answerTrace` reports `readerMode` (`none`, `direct`, or `reasoning`),
`temporalHints`, and `timeReferences`, plus `queryExpansion` when
`options.queryExpansion` is not `off`.

`options.factKeys` (on `memory.retrieve` and `memory.answer`, default `false`)
lets claims written by LLM fact extraction (`quipu jobs run extract`) act as
extra search keys. An assertion hit is returned as its source chunk or message,
never as the claim, and raw lines show the claims' event dates as
`[event YYYY-MM-DD]`. The trace gains a `factKeys` block. With the option off,
assertions take no part in retrieval. See
[algorithms.md](algorithms.md#fact-keys).

`options.facts` (on `memory.retrieve` and `memory.answer`, default `false`)
puts the matching claims that consolidation (`--consolidate on`) found
replaced, each with the claim that replaced it, ahead of the raw evidence, as
a `<facts>` section of dated lines: `(superseded, YYYY-MM-DD to YYYY-MM-DD)`
and `(current, from YYYY-MM-DD)`. A claim with no replacement is not listed,
so there is no section when the question touches no replaced fact. The section
uses at most 30% of the token budget, taken from the raw evidence. The facts
are returned in `context.currentFacts` as items of type `fact` whose evidence
is the message they were drawn from; a superseded one has
`state: "superseded"` and `validTo` set. The trace gains a `facts` block. `Update` nodes are never returned as
items. See [algorithms.md](algorithms.md#the-facts-section).

A question that names a time ("what did I buy 10 days ago?", "who did I go
with last Saturday?") needs no option. With `time.validAt` given, the time is
resolved by date arithmetic to a window of days. What people said inside that
window is placed ahead of the other candidates, most relevant first, using at
most half the token budget; the resolved date is stated on a
`Time references:` line (`"last Saturday" = 2023-03-04 (Sat)`) after
`Current date:`; and each session dated inside the window says so in its
header. A question that names no time is unaffected. The trace gains a
`timeAnchors` block. See [algorithms.md](algorithms.md#time-anchors).

Pattern nodes need no option. When the background work has built a node from
occasions that recur (the same kind of thing told on six or more days), and
the question is about those occasions, the node is placed ahead of the raw
evidence in a `<patterns>` section and returned in `context.patterns` as one
item of type `pattern`. Its text says that the memory worked it out and from
how many occasions, and its evidence is the messages of those occasions, each
quoted. It uses at most 40% of the token budget. A question no node owns has
an empty `context.patterns` and the context it would have had. The trace
gains a `patterns` block when the scope has a node that could be shown. See
[algorithms.md](algorithms.md#pattern-nodes).

Summary nodes need no option either, and they are read first. When the
background work has written session and topic summaries for the scope, the
question is compared with them and with the claims under them. The topics it
is nearest are shown in a `<threads>` section ahead of the sessions, each
under its title and summary with its facts as dated lines, and are returned
in `context.threads`: a topic as one item of type `summary` whose evidence
is the message of each fact shown, quoting the fact, and a fact outside any
topic as an item of type `assertion`. When the question names a time, the
facts that happened then lead the section and the facts only said then
follow, each an item of type `assertion`. The dated facts nearest the question,
up to four, lead the topics in the order they happened, each an item of type
`assertion`, with a line under them that gives the days between them. Raw
evidence then comes only from the sessions the summaries and those facts
point at, and from sessions not summarised yet, and each session header
carries the session's title and, while the summaries fit in 15% of the
budget left after the facts and patterns sections, its summary. The section uses at most 45% of the token budget left
after the facts and patterns sections. A scope with no summaries has an empty
`context.threads` and the context it would have had. The trace gains a
`threads` block when summaries were read. See
[algorithms.md](algorithms.md#reading-the-summaries-first).

## Search V0

`memory.search` supports `mode: "fts"`, `"vector"`, `"hybrid"`, and `"graph"`.
`vector` uses the active storage adapter's text embedding and vector search when
the backend advertises that capability. `hybrid` uses reciprocal-rank fusion
over lexical and vector hits. `graph` expands lexical/hybrid seeds through
resolved entity edges before applying the normal runtime filters.

`Entity`, `Assertion` and `Update` nodes are hidden from search results
unless `labels` names the label; an `Assertion` result has type `assertion`.

`system.health.result.storage` reports backend capability flags, including
`backend`, `durable`, `fullText`, `vector`, `vectorDimensions`, and
`embeddingModel`.

Lattice-enabled CLI processes accept global storage and provider flags before
or after the subcommand: `--vector-dimensions`, `--page-size`,
`--embedding-provider`, `--embedding-url`, `--embedding-model`, and
`--embedding-api-key`. Use `quipu reindex` after changing `--embedding-provider`
or `--vector-dimensions` on an existing database to migrate all nodes, edges,
summaries, and streams to the new vector index width. The matching environment
variables are `QUIPU_VECTOR_DIMENSIONS`, `QUIPU_LATTICE_PAGE_SIZE`,
`QUIPU_EMBEDDING_PROVIDER`, `QUIPU_EMBEDDING_URL`,
`QUIPU_EMBEDDING_MODEL`, and `QUIPU_EMBEDDING_API_KEY`.

LLM-backed answer and entity-resolution providers can be configured once with
`--llm-provider`, `--llm-model`, `--llm-base-url`, `--llm-api-key`,
`--llm-temperature`, and `--llm-max-tokens`, or separately with
`--answer-provider`, `--answer-url`, `--answer-model`, `--entity-provider`,
`--entity-url`, and `--entity-model`. Matching environment variables include
`QUIPU_LLM_PROVIDER`, `QUIPU_LLM_MODEL`, `QUIPU_LLM_BASE_URL`,
`QUIPU_LLM_API_KEY`, `QUIPU_ANSWER_PROVIDER`, `QUIPU_ANSWER_MODEL`,
`QUIPU_ENTITY_PROVIDER`, and `QUIPU_ENTITY_MODEL`. See
[`docs/providers.md`](providers.md) for provider IDs, API key variables, and
config file examples.

## Inspection V0

`memory.inspect` returns the stored node, provenance references, dependent
derived memories, and stream-backed audit records that mention the inspected
qid. Provenance lists the targets of the node's `EVIDENCED_BY`, `DERIVED_FROM`
and `COMPILED_FROM` edges (relations `evidenced_by`, `derived_from`,
`compiled_from`), plus its `evidenceQid` when no edge records it. Dependents
are the live nodes derived directly from it, whatever their label. Audit
records come from the whole audit stream, read page by page, and match the qid
as a JSON string. They expose the stream name, sequence, and raw JSON payload.

## Forgetting V0

`memory.forget` accepts explicit `selector.qids` and query-based selectors with
`selector.query`, `selector.scope`, and `selector.timeWindow`. Dry runs return
the same closure report without mutating storage.

A query selector selects every full-text match, not only the best-ranked ones,
so a dry run reports the full set a forget would touch.

When propagation is enabled, forgetting a raw evidence node tombstones every
node derived from it through `EVIDENCED_BY` or `DERIVED_FROM` edges, whatever
its label and at any depth: facts, preferences, procedures, memory cards,
episodes, and any new derived label. Core summaries compiled from those nodes
are contaminated and tombstoned, and entities that only forgotten messages
mention are forgotten. Each node is reported once per request. The
result reports matched roots, deleted or redacted roots, invalidated fact-like
memories, contaminated summaries, and per-node actions in `report`. The
closure follows edges, so it is complete at any store size. See
[algorithms.md](algorithms.md#forgetting-v0).

`mode` is `hard_delete`, `redact` or `expire`. In every mode the node's
properties are replaced by a tombstone that keeps its qid, label and edges
and none of its text, and the node leaves the full-text and vector indexes.
The modes differ in what the tombstone records: `redact` leaves `state:
"redacted"` and is counted in `nodesRedacted`; `hard_delete` and `expire`
leave `state: "deleted"` and are counted in `nodesDeleted`. Nodes reached
through propagation are always tombstoned as `hard_delete`.

`jobsQueued` lists the jobs the call queued: one `summary` job and one
`pattern` job for each scope that lost a summary or a pattern node, which
rebuild that scope's nodes from what remains. It is empty for a dry run and
when nothing derived by those jobs was forgotten. Forgetting also purges any
`SYNAPSE` edges incident to forgotten QIDs or whose `evidenceQids` reference a
forgotten turn or feedback record.

## Bayesian Synaptic Plasticity

Quipu learns associative co-utility links (`SYNAPSE` directed edges, QID prefix
`q_syn_`) between memories without requiring manual reward labels:

1. **Retrieval logging:** When `options.logRetrieval` is `true` on
   `memory.retrieve` or `memory.answer` (the default, and enforced automatically
   by `quipu-mcp` whenever `sessionId` is supplied), Quipu persists a
   `Retrieval` node recording `query`, `sessionId`, candidate `itemQids`, and
   reader `supportQids`.
2. **Implicit conversational attribution:** On the next `memory.remember` call
   in the same scope/`sessionId`, Quipu compares the user's follow-up reaction
   against the preceding retrieval and classifies the turn into one of four
   outcomes:
   - `adopted`: excitatory `+delta_alpha` updates wire co-confirmed items
     (`A <-> B`).
   - `selective_correction`: confirmed anchors wire inhibitory `+delta_beta`
     suppression edges (`A -| C`) against rejected confounders or distractors.
   - `missing_context_nudge`: searches for the overlooked earlier memory `B`
     alluded to by the user and wires an excitatory hindsight bridge (`A -> B`)
     so future queries hitting only `A` pull `B` automatically.
   - `neutral_topic_shift`: no synaptic mutation.
3. **Conjugate Beta LCB scoring & anti-echo-chamber guarantees:** Each `SYNAPSE`
   edge stores `{alpha, beta, excitatoryCount, inhibitoryCount, clusterHashes,
   evidenceQids, updatedAt}` starting from an uninformative `Beta(1.0, 1.0)`
   prior. Retrieval evaluates the Lower Confidence Bound (`z = 0.85`) above the
   `0.50` neutral baseline, so uncorroborated priors and weak single-turn LLM
   self-citations produce strictly `0.0` weight (`Δ_synapse = 0`), while
   query-cluster hash deduplication prevents repeated identical queries from
   self-reinforcing. Verified excitatory synapses boost co-useful items via
   hub-dampened Noisy-OR and pull up to four 1-hop partners into the candidate
   window; verified inhibitory synapses attenuate or evict confounders.
4. **Explicit feedback, sleep decay, and forgetting:** `memory.feedback`
   (`helpful` / `harmful`) updates pairwise `SYNAPSE` posteriors directly;
   `memory.sleep.run` applies homeostatic decay (`gamma = 0.97`) toward
   `(1.0, 1.0)` and seeds strong cross-session synapses from Leiden communities;
   `memory.forget` purges any `SYNAPSE` edge touching or evidenced by forgotten
   nodes.

## Cognitive & Speculative Methods

- **`memory.sleep.run`:** Runs iterative multi-wave offline consolidation
  (`scope?`, `mode?: "auto" | "llm_only" | "deterministic"`, `waves?: 1..5`,
  `metathink?: boolean`, `owner?`, `branchId?`). Wave 1 drains pending entity,
  extract, consolidate, summary, pattern, and cognitive jobs. Waves 2–3 detect
  and resolve `Contradiction` nodes, compile procedural `Playbook` nodes, and
  run a **topological CSR Leiden community wave** (`CALL algo.leiden`, stored
  with `synthesisMethod: "leiden_community"`) that discovers non-local
  multi-session clusters connected across shared entities, provenance, or
  `SYNAPSE` edges and distills grounded cross-session `Fact` / `Preference`
  insights (`q_ins_...`). Wave 4 calibrates outcome reliability, decays
  `SYNAPSE` posteriors, and—when `metathink: true`—runs `memory.metathink.run`.
- **`memory.metathink.run`:** Runs second-order cognitive metathinking (`scope?`,
  `mode?: "auto" | "llm" | "deterministic"`, `limit?`, `branchId?`) returning
  `{ mode, retrievalsAudited, searchCuesAdded, factsAudited, factsQualified,
  inquiriesWritten, inquiriesOpen, inquiryQids }`:
  1. *Retrieval Autopsy:* Enriches missed or budget-truncated target memories
     with up to 6 compact `searchCues` phrases while preserving raw
     `content`/`text` verbatim.
  2. *Abstraction Hygiene:* Audits `current` `Fact` / `Preference` / `Procedure`
     nodes against `EVIDENCED_BY` raw `Message` quotes (batched up to 12 pairs
     per JSON LLM call plus structural speaker/qualifier checks), marking
     decontextualized claims with `metathinkAudit: "scope_qualified"`,
     `auditNote`, and `confidence <= 0.55`.
  3. *Generative Lines of Thought (`Inquiry` nodes, `q_inq_...`):* Synthesizes
     idempotent open `Inquiry` nodes (`question`, `rationale`,
     `suggestedQueries`, `priority`, `status: "open"`, `EVIDENCED_BY` edges;
     deduplicated at Jaccard `>= 0.55`) across unresolved `Contradiction`s,
     near-promotion `Hypothesis` nodes, and disconnected high-degree `Entity` /
     `Mechanism` clusters.
- **`memory.world.sync`:** Audits workspace files and git state (`scope?`,
  `workspaceRoot?`, `paths?`, `gitHead?`, `dryRun?`) against anchored claims,
  transitioning drifted claims to `state: "suspect"`.
- **`memory.aggregate`:** Executes exhaustive set-level, slot, and quantitative
  aggregations (`query?`, `scope?`, `slotKey?`, `operation?`, `groupBy?`,
  `time?`, `includeEvidence?`) without top-k prompt truncation.
- **`memory.cartridge.export` & `memory.cartridge.list` (`quipu cartridge`,
  `--mount <path>`):** Exports portable `.lattice` knowledge cartridges
  (`outputPath`, `name?`, `scope?`, `labels?`, `includeRaw?`,
  `maxPrivacyClass?`) and lists read-only cartridges mounted via repeatable
  `--mount <path>`.
- **`memory.preflight`:** Sub-5ms zero-LLM pre-action check (`scope?`,
  `intent?`, `toolName?`, `command?`, `filePaths?`, `stateTags?`, `limit?`,
  `branchId?`) returning matching `landmines` (hazardous `CausalRule`s),
  `deadEnds` (falsified `Hypothesis` warnings), `playbooks`, prospective
  `wakeups`, and unresolved `contradictions`.
- **`memory.zoom`:** Multi-resolution graph drill-down (`qid`, `depth?: 1..3`,
  `limit?: 1..100`, `branchId?`) traversing `EVIDENCED_BY`, `DERIVED_FROM`,
  `COMPILED_FROM`, `SUMMARIZES`, `EXEMPLIFIES`, `CONTRADICTS`, `ILLUMINATES`,
  `ANOMALY_OF`, and `SYNTHESIZES` edges from abstract nodes down to raw
  messages, tool calls, and observations.
- **`memory.branch.create` / `list` / `diff` / `merge` / `abort`:** Instant
  Copy-on-Write speculative memory branches. Any scoped RPC (`memory.remember`,
  `memory.retrieve`, `memory.answer`, `memory.search`, `memory.sleep.run`,
  `memory.preflight`, `memory.zoom`, `memory.core.consolidate`) accepts an
  optional `branchId` to read and write inside an isolated branch without
  mutating `main`. `memory.branch.merge` commits validated discoveries atomically
  and reconciles single-value slot collisions; `memory.branch.abort` discards
  speculative clutter and, when `distillFailure: true` is passed with
  `hypothesis` (plus optional `rejectionReason`, `wakeTriggers`, `evidenceText`),
  records a falsified `Hypothesis` warning on `main` so future agents avoid
  repeating the dead-end.

## Live Agent Session Tap & Concurrent Studio Dogfooding

The Python SDK includes a zero-dependency live transcript tap
(`python3 -m quipu.tap`) that incrementally ingests coding-agent JSONL session
logs (Claude Code `~/.claude/projects/.../*.jsonl`, OpenCode, Codex, and
OpenAI-style `{role, content, timestamp, session_id}` JSONL) into Quipu:

```bash
# Live-tail Claude Code sessions with built-in local GGUF embeddings & reranker:
PYTHONPATH=sdk/python/src python3 -m quipu.tap ~/.claude/projects/ \
  --db ~/.quipu/default/quipu.lattice \
  --embedding-provider local \
  --reranker-url local \
  --watch \
  --sleep-every 20 \
  --sleep-on-idle

# Watch the live memory graph evolve in Quipu Studio with zero lock contention:
quipu --db ~/.quipu/default/quipu.lattice dashboard --read-only --port 7338
```

`quipu.tap` auto-derives `scope.projectId` from each session's `cwd` (or
`--project`), maps tool invocations and failures into clamped `toolCalls` and
`observations`, persists exact byte offsets in `<db>.tap-cursor.json` (or
`--state-file`) alongside deterministic `idempotencyKey` hashes so restarts
never duplicate turns, and triggers `memory.sleep.run` every `--sleep-every N`
turns (or `--sleep-on-idle`). Running `quipu dashboard --read-only` opens the
`.lattice` file as a concurrent LatticeDB 0.24.0 cross-process WAL snapshot
reader, exposing live nodes, `SYNAPSE` edges, and `engineMetrics` without
blocking the active writer.
