# Quipu Two-Paper Publication Strategy & Non-Overlap Roadmap

*(Note: `LatticeDB` storage-engine internals are strictly out of scope for Quipu publications and belong exclusively to the separate `LatticeDB` paper; Quipu cites/treats `LatticeDB v0.25.0` purely as an external embedded graph, vector, and full-text database dependency.)*

---

## 1. Honest Competitiveness Audit (Area-Chair Calibration)

| Paper | Target Venue & Window | Current Readiness | Honest AC Verdict & What Makes It Win |
| :--- | :--- | :--- | :--- |
| **Paper 1: Quipu** (*Cognitive Memory Architecture*) | **arXiv** (Immediate) + **ICML Main** (Jan 14/22) $\to$ **NeurIPS Main** (May) | **Ready Now (`8.5/10`)** ([main.tex](main.tex), [build_submissions.sh](build_submissions.sh)) | **Competitive today.** Focused strictly on Quipu's three cognitive memory contributions: (1) *Asynchronous Consolidative Sleep* over audit-isolated `QuipuMemory` Leiden communities, (2) *Bitemporal Provenance Graph Organization, Graph-Preserving Cross-Encoder RRF, & Zero-Leakage Transitive Erasure* (Proposition 1), and (3) *Graph-Native `SYNAPSE` & Beta-Binomial `CognitiveCheck` Metathinking*. Backed by non-overlapping 95% CIs (`73.16 [69.6, 76.7]` vs `55.64` RAG and `38.6–51.2` external systems with `13%–47%` post-forget leakage), benchmark-best $d=2..5$ causal reach (`71.1 / 62.7 / 48.5 / 39.4`), 3 reader models (`Haiku 4.5`, `GPT-4o-mini`, `GPT-4o`), 3 stream permutations (`49 ms` `p50`), `1.32M`-token scaling, and full `LoCoMo-10` (`85.7%`) + `LongMemEval-S` (`78.2%`). |
| **Paper 2: QuipuBench-1K & Crucible** (*Longitudinal + Spatial Memory Benchmark*) | **NeurIPS Datasets & Benchmarks Track** (Mid-May) | **Foundation Built (`6.0/10` today $\to$ `9.0/10` by May)** | **High-impact standalone D&B paper once expanded across the 4.5-month runway to May.** Paper 1 uses the 210-probe `v0.1` diagnostic slice to test Quipu's ablations. Scaling to `1,050+` naturalistic + real git-commit *World-State Drift* probes, bundling the **Quipu Crucible 3D Spatial/Procedural Arena** (`evals/src/quipu_evals/crucible/`), adding a human baseline + Cohen's $\kappa$ grader audit, and releasing a turnkey multi-vendor leaderboard (`Mem0`, `Zep`, `Letta`, `HippoRAG 2`, `LangMem`, `Cognee`, `Flat RAG`, `Full-Context`, `Quipu`) makes Paper 2 a category-defining NeurIPS D&B submission. |

---

## 2. Strict Non-Overlap Matrix (Paper 1 vs. Paper 2, Zero Overlap with LatticeDB Paper)

| Dimension | Paper 1: *Quipu* (Core ML — ICML / NeurIPS Main) | Paper 2: *QuipuBench-1K & Crucible* (NeurIPS D&B) | Boundary vs. Separate *LatticeDB* Paper |
| :--- | :--- | :--- | :--- |
| **Primary Question** | How should an agent memory system consolidate cross-session insights off-path, self-improve from natural dialogue, fuse 1-hop rerankers with multi-hop graphs, and unlearn without leakage? | How should the research community evaluate multi-epoch longitudinal reasoning, unannounced codebase/world-state drift, spatial-procedural skill transfer, and post-erasure leakage? | Quipu claims **zero** storage-engine internals (no `Span`/`BLOBS` B+Tree, VSQ8 SIMD, LPR1 wire format, or MVCC page-table claims); `LatticeDB` is treated purely as an external dependency via `build.zig.zon`. |
| **Core Formalism** | Bitemporal Provenance Graph $(\mathcal{G}_\tau, \sigma, \iota)$, Proposition 1 (*Zero Post-Forget Derivative Leakage*), Beta-Binomial `CognitiveCheck` gating, Graph-Preserving CE RRF formula. | Formal taxonomy of 9 longitudinal + spatial memory failure modes, psychometric difficulty calibration, endpoint lexical-orthogonality verifiers, and standardized post-erasure leakage audit. | Separate *LatticeDB* paper owns all storage data structures, MVCC `fork()`/`diff()` engine mechanics, quantization kernels, and DB microbenchmarks. |
| **Evaluation Suite** | `QuipuBench-Longitudinal` `v0.1` (`N=210` diagnostic probes), `LoCoMo-10` (`1,986` Qs), `LongMemEval-S` (`500` Qs). | `QuipuBench-1K` (`N >= 1,050` naturalistic + git-drift probes) + `Quipu Crucible` (15-level 3D spatial/puzzle procedural memory arena) + Human baseline & inter-annotator $\kappa$. | — |

---

## 3. Execution Timeline (Quipu Focus Only)

1. **Immediate (Paper 1 — arXiv Preprint & ICML / NeurIPS Main Submission)**:
   - Upload `paper/dist/quipu_arxiv_bundle.tar.gz` to **arXiv** (`cs.AI` / `cs.CL`).
   - Submit anonymized `paper/dist/quipu_anonymous_review.pdf` to **ICML** (Jan 14 abstract / Jan 22 full paper) or **NeurIPS Main** (May).
2. **January – May (Paper 2 — `QuipuBench-1K` & `Crucible` Buildout for NeurIPS D&B)**:
   - **Milestone A (Naturalistic & World-State Git Drift Corpus, `N = 1,050`)**: Expand `evals/src/quipu_evals/longitudinal/` with multi-day naturalistic software engineering & research transcripts where real file/symbol mutations occur between chat epochs, testing stale-fact invalidation alongside the 7 cognitive faculties.
   - **Milestone B (`Quipu Crucible` 3D Spatial & Procedural Memory Suite)**: Expand `evals/src/quipu_evals/crucible/` to 15 progressive 3D levels testing cross-episode symbol decoding, hazard causal rules, and procedural transfer curves across episodes `1..20`.
   - **Milestone C (Human Baseline, Grader Audit & Public Leaderboard)**: Measure human accuracy + human-vs-LLM judge Cohen's $\kappa$, benchmark 8+ open/commercial memory systems (`Mem0`, `Zep/Graphiti`, `Letta`, `HippoRAG 2`, `LangMem`, `Cognee`, `Flat RAG`, `Full-Context`, `Quipu`), and submit to **NeurIPS Datasets & Benchmarks** in May.
