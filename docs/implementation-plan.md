# Quipu Remaining Work

This backlog tracks what remains from `SPEC.md` after the current Lattice-backed
core prototype. Items are ordered by the path from prototype to usable release.

## P0: Release-Critical

### 1. Daemon Transports and SDK Connection

Status: `serve-stdio` exists, and Python/TypeScript `local` helpers can
auto-start that stdio core with an optional DB path. Socket, pipe, and HTTP
daemon transports are not complete.

Remaining:

- Add Unix domain socket transport for macOS/Linux.
- Add named pipe transport for Windows.
- Add localhost HTTP transport for browser/devtools use.
- Implement daemon lifecycle commands: `start`, `stop`, `restart`, and richer
  `status`.
- Teach Python and TypeScript SDKs to discover and recover a long-running daemon
  once socket/HTTP transports exist.

Acceptance:

- SDK default path talks to a running daemon without opening the DB directly.
- `quipu status` distinguishes stopped, starting, healthy, and degraded states.
- Transport integration tests cover stdio, socket, and HTTP.

### 2. Schema Metadata and Migrations

Status: schema metadata, an initial migration record, and schema-aware
`quipu verify` checks exist. A full migration runner is not complete.

Remaining:

- Add an idempotent migration runner.
- Verify base node fields, known edge types, stream/job invariants, index policy,
  and migration compatibility.
- Expand `quipu verify` with `schema`, `indexes`, `streams`, and `retrieval`
  checks.

Acceptance:

- Opening an old DB applies or rejects migrations deterministically.
- Verification explains every invariant failure with qid/context.

### 3. Packaging and Installation (Deferred Until Post-Dev Release Readiness)

Status: Quipu is currently in active dev-release development; source builds use
Zig `0.16.0` and a local `liblattice 0.21.0` build. CI/CD release automation and
package publishing are intentionally deferred until runtime, daemon, and memory
quality milestones settle.

Tracked for release CI/CD setup:

- Add `.github/workflows/release.yml` to build and sign/notarize prebuilt
  `quipu` binaries for macOS (arm64/x86_64), Linux (x86_64/aarch64), and
  Windows, statically linking or bundling `liblattice 0.21.0` so end-users do
  not need Zig `0.16.0`, `lattice.h`, or system `liblattice` installed.
- Update `scripts/install.sh` (and add a Homebrew formula) to download
  checksum-verified prebuilt release binaries by default, keeping source build
  as a `--from-source` fallback.
- Publish `@quipu/memory` and `@quipu/mcp` (removing `"private": true` in
  `mcp/package.json`) to npm, and `quipu-memory` to PyPI, with automatic
  prebuilt binary discovery/download when `quipu` is not already on `PATH`.
- Add end-to-end release smoke tests verifying `npx @quipu/mcp`,
  `pip install quipu-memory`, and `npm install @quipu/memory` on clean runners.

Acceptance:

- Fresh machine install can run `quipu init`, `remember`, `retrieve`, `verify`,
  and SDK examples in under five minutes.

## P1: Core Semantics

### 4. Full Memory Model

Status: raw `Session`/`Turn`/`Message`, `ToolCall`, `Observation`, `Episode`,
`MemoryCard`, `Fact`, `Preference`, `Procedure`, and `Core` have first-pass
support.

Remaining:

- Add `Entity`, `Goal`, `Constraint`, `Skill`, `Summary`, `Reflection`, and
  persisted `RetrievalTrace` nodes.
- Add graph edges for `ABOUT`, `SUBJECT`, `OBJECT`, `SUPERSEDES`,
  `CONTRADICTS`, and utility links.
- Add schema validation and conformance fixtures for new public behavior.

Acceptance:

- Each derived node is evidence-linked and scoped.
- Contradictions are represented, not silently overwritten.

### 5. Provider System

Status: deterministic extractor/plugin boundary exists.

Remaining:

- Add config-driven embedding providers.
- Add LLM extraction providers.
- Add reranker providers.
- Validate provider output against schemas before writes.
- Quarantine invalid provider output and surface provider errors in jobs.

Acceptance:

- Invalid provider output cannot mutate memory.
- Provider failures create inspectable job errors without corrupting state.

### 6. Retrieval Quality

Status: scoped lexical/vector/hybrid search, needs filtering, token budgeting,
warnings, and score traces exist.

Remaining:

- Add query planning with entity/keyword extraction.
- Add graph expansion and activation.
- Add MMR diversification.
- Add stale and contradiction warnings.
- Add optional reranking.
- Share budget logic between prompt and JSON context formats.

Acceptance:

- Retrieval traces show source, graph expansion, scoring, reranking, budget, and
  dropped-item decisions.

### 7. Workers and Jobs

Status: stream materialization, leasing, completion, failure, and deadlettering
exist.

Remaining:

- Add long-running worker loops for extraction, entity resolution,
  consolidation, forgetting, feedback/utility, and verification.
- Add retry backoff and durable offsets.
- Add crash/replay safety tests.

Acceptance:

- Restarting during active jobs does not lose, duplicate, or corrupt work.

### 8. Consolidation, Utility, and Forgetting

Status: deterministic core consolidation and an edge-based forgetting closure
exist. The closure, supersession and verification have no store-size caps and
are tested past 5,000 nodes. `quipu verify leaks` checks tombstoned raw text
against fingerprints.

Remaining:

- Add evidence-linked `Summary` and `Reflection` nodes.
- Rebuild contaminated summaries when forgetting mixed-evidence memories.
- Update utility scores from retrieval traces and explicit feedback.
- Extend the exact-string leak scan (`quipu verify leaks`) beyond tombstoned
  raw text to stream payloads such as logged queries.
- Close deletion over persisted retrieval traces.

Acceptance:

- Forgetting exact deleted strings has zero synthetic leakage.
- Mixed-evidence summaries are rebuilt without deleted text.

## P2: Benchmarks and Research Surface

### 9. Benchmark Expansion

Status: synthetic smoke benchmark exists for Q0, core in-memory, and optional
Lattice-backed core runs. A normalized external smoke path and LoCoMo mini
fixture exist to validate replay, retrieval, grading, forgetting, manifests, and
readiness gates before full external datasets are wired in.

Remaining:

- Add full LoCoMo dataset adapter.
- Add LongMemEval adapter.
- Add MemoryAgentBench adapter.
- Add Q0-Q13 baselines and ablations.
- Generate latency, storage, token, cost, and failure reports.

Acceptance:

- Benchmark reports are reproducible from one command and include commit,
  config, storage backend, LatticeDB version, and metrics.

### 10. MCP and Host Integrations

Status: MCP tools, documentation/schema resources, and workflow prompts exist.

Remaining:

- Add host-specific examples for Claude Desktop, Codex, local model runners, and
  agent frameworks.
- Add resource templates once daemon transports are stable.
- Add LangChain, LlamaIndex, Vercel AI SDK, OpenAI Agents, AutoGen, and CrewAI
  adapters after SDK daemon connection stabilizes.

Acceptance:

- A host can install Quipu, discover its protocol resources, remember a turn,
  retrieve context, and forget memories without custom glue code.
