# Quipu MCP Adapter

Expose Quipu memory tools to MCP-compatible hosts (Claude Desktop, Claude Code,
Cursor, OpenCode) while keeping all memory semantics in the Quipu JSON-RPC core.

The adapter is a dependency-free Node stdio server. It speaks MCP JSON-RPC on
stdin/stdout and forwards tool calls to `quipu serve-stdio`.

## Usage

Build the core binary first:

```bash
cd ../core
zig build
```

Then run the adapter (with LatticeDB 0.24.0 built-in local GGUF embeddings & reranker):

```bash
QUIPU_EMBEDDING_PROVIDER=local \
QUIPU_RERANKER_URL=local \
node mcp/src/server.mjs --db ~/.quipu/default/quipu.lattice
```

By default the adapter uses `core/zig-out/bin/quipu serve-stdio` (or `~/.quipu/bin/quipu`).
To point at a different core binary, set `QUIPU_CORE_BINARY`.

### Environment & CLI Passthrough

`quipu-mcp` forwards both CLI flags and environment variables to the underlying
Quipu daemon:

- `QUIPU_DB_PATH` / `--db <path>`: `.lattice` database path.
- `QUIPU_EMBEDDING_PROVIDER=local` / `--embedding-provider local`: LatticeDB 0.24.0 zero-network local GGUF embeddings (`bge-small`, 384d).
- `QUIPU_RERANKER_URL=local` / `--reranker-url local`: LatticeDB 0.24.0 local GGUF cross-encoder reranker (`local` or `local://<model>`).
- `QUIPU_ENCRYPTION_KEY` / `--encryption-key <key>`: XChaCha20-Poly1305 AEAD encrypted-at-rest `.lattice` vault passphrase.
- `QUIPU_MOUNTS` / `--mount <path>` (repeatable): mount read-only `.lattice` knowledge cartridges alongside the primary database.
- `QUIPU_WORKSPACE_ROOT` / `--workspace-root <dir>`: workspace root directory for `quipu_world_sync` belief-drift checks.
- `QUIPU_PROJECT_ID`, `QUIPU_USER_ID`, `QUIPU_AGENT_ID`, `QUIPU_TENANT_ID`, `QUIPU_MCP_AUTO_SCOPE`: default workspace and git auto-scoping.

## Tools

- `quipu_health`: runtime health, storage capabilities, and worker state.
- `quipu_verify`: verify schema, provenance, temporal slots, forgetting tombstones, streams, and leak invariants.
- `quipu_remember`: store conversation turns, `toolCalls`, and `observations` (triggers implicit Bayesian synaptic attribution when paired with prior `sessionId` retrievals).
- `quipu_retrieve`: retrieve scoped context packets (`thinkingMode`: `auto|convergent|continuation|expansive|aggregative`, plus `cacheLayout`, `salienceThreshold`, and `twoHop`; defaults `options.logRetrieval: true` when `sessionId` is provided).
- `quipu_answer`: retrieve scoped evidence and synthesize an evidence-backed answer.
- `quipu_search`: lexical, vector, hybrid, or graph search over stored items.
- `quipu_inspect`: inspect a memory item with provenance, dependents, and audit events.
- `quipu_forget`: dry-run or propagate forgetting (`hard_delete`, `redact`, `expire`).
- `quipu_feedback`: record retrieval utility ratings and corrections.
- `quipu_core_get`, `quipu_core_update`, `quipu_core_consolidate`: read, write, and compile scoped working-memory blocks.
- `quipu_sleep`: run multi-wave sleep-time rumination, playbook compilation, Leiden community synthesis, synaptic decay/calibration, and optional `metathink`.
- `quipu_metathink_run`: run second-order retrieval autopsy (`searchCues`), abstraction hygiene (`scope_qualified`), and `Inquiry` ("Lines of Thought") synthesis.
- `quipu_world_sync`: check workspace files/git state for belief drift (`state: "suspect"`).
- `quipu_aggregate`: run exhaustive set-level, slot, or quantitative aggregations without top-k truncation.
- `quipu_cartridge_export`, `quipu_cartridge_list`: export portable `.lattice` knowledge cartridges and list mounted cartridges.
- `quipu_preflight`: sub-5ms pre-action guardrail check for landmines, dead-ends, playbooks, wakeups, and contradictions.
- `quipu_zoom`: multi-resolution provenance drill-down from abstract nodes to raw episodes.
- `quipu_branch_create`, `quipu_branch_list`, `quipu_branch_diff`, `quipu_branch_merge`, `quipu_branch_abort`: speculative Copy-on-Write memory branches.

## Resources

- `quipu://health`
- `quipu://core/project`
- `quipu://core/user`
- `quipu://core/{blockKey}`
- `quipu://docs/readme`
- `quipu://docs/spec`
- `quipu://protocol/methods-schema`
- `quipu://evals/synthetic-suite`

## Prompts

- `quipu_retrieve_context`: retrieve scoped memory for a host model task.
- `quipu_remember_turn`: store a user or assistant turn before continuing.
