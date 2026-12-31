# Three-Paper Publication Portfolio & Non-Overlap Strategy

This document defines the strict intellectual partitioning, competitiveness bar, target venues, and execution milestones across the three-paper research portfolio built from **Quipu**, **QuipuBench / Crucible**, and **LatticeDB**.

---

## 1. Honest Competitiveness Audit (Area-Chair Calibration)

| Paper | Target Venue & Window | Current Readiness | Honest AC Verdict & What Makes It Win |
| :--- | :--- | :--- | :--- |
| **Paper 1: Quipu** (*Cognitive Memory Architecture*) | **arXiv** (Immediate) + **ICML Main** (Jan 14/22) $\to$ **NeurIPS Main** (May) | **Ready Now (`8.5/10`)** ([main.tex](main.tex), [build_submissions.sh](build_submissions.sh)) | **Competitive today.** Novel 3-claim synthesis (*Consolidative Sleep* + *Zero-Leakage Provenance Closure Theorem* + *Graph-Native `SYNAPSE` & Beta-Binomial `CognitiveCheck` Metathinking*), backed by non-overlapping 95% CIs (`73.16 [69.6, 76.7]` vs `55.64` RAG and `38.6–51.2` external systems with `13%–47%` post-forget leakage), 3 model families (`Haiku 4.5`, `GPT-4o-mini`, `GPT-4o`), 3 permutations (`49 ms` `p50`), `1.32M`-token scaling, and full external `LoCoMo-10` (`85.7%`) + `LongMemEval-S` (`78.2%`). |
| **Paper 2: QuipuBench-1K & Crucible** (*Longitudinal + Spatial Arena Benchmark*) | **NeurIPS Datasets & Benchmarks Track** (Mid-May) | **Foundation Built (`6.0/10` today $\to$ `9.0/10` by May)** | **Needs expansion before May to be elite standalone D&B.** Paper 1 uses the 210-probe controlled diagnostic protocol (`v0.1`). Expanding to `1,000+` naturalistic + git-mutation *World-State Drift* probes, integrating the **Crucible 3D Spatial/Procedural Arena**, adding a human baseline + Cohen's $\kappa$ grader audit, and shipping a 1-command Docker/PyPI multi-vendor leaderboard (`Mem0`, `Zep`, `Letta`, `HippoRAG`, `LangMem`, `Cognee`, `Full-Context`) makes this a premier NeurIPS D&B submission. |
| **Paper 3: LatticeDB** (*Embedded Single-File Agent Storage Engine*) | **PVLDB (VLDB Rolling)** (Mar/Apr 1st) or **MLSys** (Oct 30) / **CIDR** | **Engine Complete (`7.5/10` today $\to$ `9.0/10` with systems microbenchmarks)** | **Highly competitive if framed around agent-specific storage primitives**, NOT generic "yet another graph+vector DB." Wins on 4 co-designed primitives that SQLite+sqlite-vec+DuckDB+Kùzu+Qdrant lack together: (1) $O(1)$ MVCC CoW `database_fork()` + `database_diff_json()` across graph CSR + HNSW + BM25 for speculative agent rollbacks, (2) 16B `LATTICE_VALUE_SPAN` + zero-copy `subspan` content-addressed LZ4 `BLOBS` (`2.4x` footprint cut), (3) predicate-pushed two-tier VSQ8 HNSW + filtered conjunctive BM25 + PPR in one ACID read txn, and (4) zero-IPC in-process quantized GGUF inference (AMX/Metal/SIMD). |

---

## 2. Strict Non-Overlap Matrix (Zero Self-Plagiarism, High Citation Synergy)

| Dimension | Paper 1: *Quipu* (Core ML) | Paper 2: *QuipuBench-1K & Crucible* (NeurIPS D&B) | Paper 3: *LatticeDB* (PVLDB / MLSys) |
| :--- | :--- | :--- | :--- |
| **Primary Question** | How should an agent memory system consolidate cross-session insights, self-improve from dialogue, and unlearn without leakage? | How should the community measure longitudinal reasoning, world-state code drift, spatial-procedural transfer, and post-erasure leakage? | How should an embedded single-file storage engine co-design MVCC branching, graph CSR, quantized HNSW, BM25, and blob spans for local-first agents? |
| **Core Formalism / Theory** | Bitemporal Provenance Graph $(\mathcal{G}_\tau, \sigma, \iota)$, Proposition 1 (*Zero Post-Forget Derivative Leakage*), Beta-Binomial `CognitiveCheck` gating, Graph-Preserving CE RRF. | Formal taxonomy of 9 longitudinal + spatial memory failure modes, psychometric item-difficulty calibration, endpoint lexical-orthogonality bounds, and leakage audit protocol. | Unified MVCC page-table CoW `fork()`/`diff()` semantics across B+Tree, CSR adjacency, inverted FTS lists, and 2-tier VSQ8 HNSW; 16B `Span` subspan deduplication calculus. |
| **Storage Treatment** | Treats `LatticeDB` as an abstract embedded ACID substrate (1 subsection, citing LatticeDB). | Storage-agnostic black-box evaluation protocol across 8+ external memory engines. | Full systems internals: page layout, WAL recovery, XChaCha20-Poly1305 page encryption, inline FTS posting lists, VSQ8 SIMD kernels, AMX/Metal GGUF execution. |
| **Evaluation Suite** | `QuipuBench-Longitudinal` `v0.1` (`N=210` diagnostic probes), `LoCoMo-10` (`1,986` Qs), `LongMemEval-S` (`500` Qs). | `QuipuBench-1K` (`N >= 1,050` naturalistic + tool/git-drift probes) + `Quipu Crucible` (15-level 3D spatial/puzzle procedural memory suite) + Human baseline. | Systems microbenchmarks: `fork()`/`diff()` latency vs file size, VSQ8 filtered recall/QPS vs Qdrant/sqlite-vec/LanceDB, PPR+Cypher latency vs Kùzu/Neo4j/DuckDB, `Span` buffer-pool hit rates. |

---

## 3. Execution Timeline

1. **Immediate (Week 1 — Paper 1 Release & ICML Submission)**:
   - Upload `paper/dist/quipu_arxiv_bundle.tar.gz` to **arXiv** (`cs.AI` / `cs.CL` / `cs.DB`) to establish public timestamped priority.
   - Register abstract (**Jan 14 AoE**) and submit anonymized `paper/dist/quipu_anonymous_review.pdf` (formatted to ICML 2-column stylesheet if targeting **ICML Jan 22 AoE**, or hold for **NeurIPS Main** in May).
2. **February – March (Paper 3 — `LatticeDB` Systems Benchmarks & PVLDB Submission)**:
   - In `~/github/latticedb`, build the standalone C/Zig/Python systems microbenchmark harness comparing `LatticeDB v0.25.0` against `SQLite + sqlite-vec + FTS5`, `DuckDB`, `Kùzu`, `LanceDB`, and `Qdrant` across:
     - CoW `fork()` + speculative write + `diff()` + rollback throughput (`10k` to `10M` nodes),
     - Predicate-pushed selective Top-$K$ vector + BM25 + 3-hop PPR tail latency (`1%` to `50%` tenant selectivity),
     - 16B `LATTICE_VALUE_SPAN` buffer-pool cache residence under constrained RAM (`64 MB` – `512 MB`),
     - In-process GGUF embedding/reranking latency vs localhost HTTP/ONNX IPC.
   - Target the **March 1 or April 1 PVLDB** rolling deadline (fast ~8-week review turnaround!).
3. **March – May (Paper 2 — `QuipuBench-1K + Crucible` Expansion for NeurIPS D&B)**:
   - Scale `QuipuBench-Longitudinal` to `1,050+` probes adding real git-commit *World-State Drift* episodes (files/symbols refactored between chat epochs) and multi-party naturalistic transcripts.
   - Formalize the 15-level **Quipu Crucible** 3D spatial/symbol/puzzle procedural memory benchmark with episodic memory transfer curves across episodes `1..20`.
   - Run human annotator agreement ($\kappa \ge 0.85$) + 8-baseline public leaderboard (`Mem0`, `Zep/Graphiti`, `Letta`, `HippoRAG 2`, `LangMem`, `Cognee`, `Flat RAG`, `200k/1M Full-Context`, `Quipu`) and submit to **NeurIPS Datasets & Benchmarks** in May.
