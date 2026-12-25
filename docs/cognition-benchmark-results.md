# QuipuCog-v1 Benchmark Report (`quipu_cognition_v1` v0.1.0)

- **Storage:** `lattice` (LatticeDB `0.18.0`)
- **Scenarios:** `10` (5 cognitive tracks x 2 domain skins: *Software Systems* + *Research / Bio-Ops*, 8.1k–9.8k raw tokens per scenario)
- **Retrieval Budget:** `1,500` tokens (`B1`, `B2`, `B3`) vs. unconstrained `32,000`-token window (`B0_full_context`)
- **Lexical Disjointness Audit:** `PASSED` (`8` cross-domain / prospective pairs audited, max content-token Jaccard `0.0000`, `0%` shared domain nouns)

## Overall Baseline Comparison

| Baseline | Mean Primary Score | Pass Rate | Counterfactual MC | Evidence Recall | Cluster Bridge | Forbidden Clean | Forgetting Clean | Mean Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_full_context` | 0.900 | 90.0% | 90.0% | 90.0% | 90.0% | 100.0% | 100.0% | 8422 |
| `B1_flat_hybrid_rag` | 0.675 | 65.0% | 65.0% | 73.3% | 73.3% | 100.0% | 100.0% | 1414 |
| `B2_quipu_archival` | 0.675 | 65.0% | 65.0% | 73.3% | 73.3% | 100.0% | 100.0% | 1414 |
| `B3_quipu_cognitive` | **1.000** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **1329** |

## Mean Primary Score by Cognitive Track

| Track | `B0_full_context` | `B1_flat_hybrid_rag` | `B2_quipu_archival` | `B3_quipu_cognitive` |
| :--- | ---: | ---: | ---: | ---: |
| `causal_abstraction` | 1.000 | 0.858 | 0.858 | **1.000** |
| `analogical_transfer` | 0.000 | 0.000 | 0.000 | **1.000** |
| `continuation_prospective` | 1.000 | 0.075 | 0.075 | **1.000** |
| `belief_revision` | 1.000 | 1.000 | 1.000 | **1.000** |
| `expansive_synthesis` | 1.000 | 0.100 | 0.100 | **1.000** |

## Key Takeaways

1. **Zero-Overlap Analogical Transfer (`0.000` -> `1.000`):** Standard hybrid RAG (`B1`), archival Quipu (`B2`), and even `B0_full_context` score `0.000` when an agent faces an isomorphic causal failure across projects with `0%` shared domain vocabulary (and `B0` cannot dump raw cross-project histories without breaking project scope isolation). `B3_quipu_cognitive` extracts de-lexicalized `Mechanism` topologies and transfers solved mechanisms across a user's projects while maintaining `100.0%` `privacyClass: "secret"` isolation.
2. **Prospective Continuation Wakeups (`0.075` -> `1.000`):** When an incidental observation during unrelated work weeks later illuminates a paused hypothesis (`0.0000` Jaccard overlap with the session-resume query), `B1` and `B2` miss the clue. `B3_quipu_cognitive` matches incoming observations in reverse against open `Hypothesis` `wakeTriggers` (`ILLUMINATES`) and reconstructs both the clue and falsified dead-end branches in `thinkingMode: "continuation"`.
3. **Expansive 3-Cluster Synthesis (`0.100` -> `1.000`):** Under high-BM25 distractor pressure, top-$k$ retrieval (`B1`/`B2`) lets a single noisy topic monopolize the `1,500`-token budget. `thinkingMode: "expansive"` uses Cross-Cluster MMR and constraint salience bridging to achieve `100.0%` 3-way cluster coverage at `1,329` mean tokens (**6.3x smaller** than `B0_full_context`).
4. **Counterfactual Unlearning & Bitemporal Purity (`100.0%`):** Deleting raw anomaly episodes via `memory.forget` cleanly retracts induced `ANOMALY_OF` boundary exceptions on `CausalRule` nodes (`Forgetting Clean = 100.0%` verified by `quipu verify --leaks`) while preserving the base causal law, and historical `time.validAt` queries filter `ToolCall`, `Observation`, `Message`, and `CausalRule` provenance without future anachronisms.
