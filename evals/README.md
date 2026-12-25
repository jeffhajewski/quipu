# Quipu Evals

For the controlled architecture study, see
[`experiments/README.md`](experiments/README.md). E1 compares actual raw passages,
extracted assertions, and their combination independently of the fixture
baseline registry. `just experiment-e1-smoke` runs its offline harness check.

Benchmark harness for Quipu memory.

## Current Suites

- `evals/suites/quipu_synthetic.yaml`: temporal truth, cross-scope leakage,
  evidence faithfulness, preference updates, and forgetting leakage.
- `evals/suites/external/locomo_mini.yaml`: LoCoMo-shaped external smoke
  fixture covering single-hop, multi-hop, temporal, adversarial, summary, and
  forgetting paths.
- `evals/suites/cognition/` (`QuipuCog-v1`, format `quipu.cognition.v1`):
  higher-order cognitive memory benchmark evaluating five tracks across two
  canonical domain skins each (`10` scenarios), a de-templated natural-prose
  holdout suite (`wild_prose.json`, `5` scenarios = `15` full scenarios total),
  and `cognition_smoke.json` (fast offline CI subset).

## QuipuCog-v1 Cognitive Memory Benchmark

`QuipuCog-v1` evaluates whether memory accumulates reusable intelligence across
phased timelines (`ingest` -> `sleep` -> `probe` -> `forget` -> `probe`),
including first-class `toolCalls` and `observations` and programmatic lexical
disjointness auditing (`LexicalOverlapAuditor`):

1. `causal_abstraction.json`: 2-factor causal rule induction, boundary
   stabilizer exceptions, and counterfactual forgetting unlearning.
2. `analogical_transfer.json`: cross-project structural mechanism transfer
   under `0%` shared domain nouns (`jaccard <= 0.02`) plus `privacyClass:
   "secret"` non-leakage controls.
3. `continuation_prospective.json`: resuming paused investigations without
   repeating falsified hypotheses while spontaneously linking zero-overlap
   incidental clues.
4. `belief_revision.json`: separating single contextual outliers from true
   regime shifts with bitemporal current vs. historical `validAt` probes.
5. `expansive_synthesis.json`: bridging three disconnected constraint clusters
   within a `1,500`-token budget to stress-test a flawed proposal.
6. `wild_prose.json`: de-templated natural conversational prose holdout suite
   covering all five cognitive tracks (`wild_causal_ml_serving_v1`,
   `wild_analogy_priority_inversion_v1`, `wild_continuation_parquet_v1`,
   `wild_revision_treasury_v1`, `wild_synthesis_kiosk_v1`) with zero
   `key=value` observation templates, zero `-> OUTCOME_CODE` arrows, zero
   heuristic magic keywords, `maxJaccard <= 0.06` lexical disjointness audits,
   and explicit post-forgetting / secret-scope abstention probes.

### Grounded Evidence Citations, Option `E` Abstention, and `--cognition-mode`

- **First-class abstention (`Option E`)**: Probes automatically expose option
  `E` (`allowAbstention: true` by default) and support `correctOption: "E"` for
  unanswerable post-`forget` or `privacyClass: "secret"` queries. Summary
  metrics report `abstentionRate` and `honestAbstentionRate`.
- **Required `citedQids` grounding**: In live `--reader-provider` mode,
  `<retrieved_context>` is treated strictly as untrusted data and the reader
  must abstain (`"E"`) when evidence is missing or cite exact bracketed IDs in
  `"citedQids"` (`[event_id]` in `B0_full_context`, `[q_...]` in `B1`..`B3`)
  that resolve to expected evidence events (`requireEvidenceCitation: true`).
  Hallucinated QIDs, distractor-only QIDs, and `ungroundedPriorGuess` answers
  (`grounding_coverage == 0.0`) fail `evidence_citation` and receive zero choice
  credit, tracked via `evidenceCitationPassRate` and `ungroundedGuessRate`.
- **`--cognition-mode`**: `cognition_runner` accepts `--cognition-mode`
  (`auto` | `llm-only` | `deterministic`, or `QUIPU_COGNITION_MODE`),
  forwarding `--cognition-mode` to the daemon and `{"mode": ...}` to
  `memory.cognition.run`.

Each run compares four baselines side-by-side:
- `B0_full_context`: chronological scope-visible raw transcript up to `32,000`
  tokens.
- `B1_flat_hybrid_rag`: `extract=false`, no background sleep jobs, hybrid
  retrieval at `1,500` tokens.
- `B2_quipu_archival`: archival extraction/consolidation/summaries/patterns,
  convergent hybrid retrieval at `1,500` tokens.
- `B3_quipu_cognitive`: archival jobs + `memory.cognition.run` and
  `options.thinkingMode` (`convergent` | `continuation` | `expansive`) at
  `1,500` tokens.

Run the fast offline CI smoke suite (`<5s`):

```bash
just cognition-smoke
```

Run the full 15-scenario `QuipuCog-v1` benchmark across all four baselines:

```bash
just cognition-bench
```

Or invoke `cognition_runner` directly (optionally passing `--storage lattice`,
`--cognition-mode auto|llm-only|deterministic`, and `--reader-provider` /
`--judge-provider` for live grounded LLM evaluation):

```bash
PYTHONPATH=evals/src python3 -m quipu_evals.cognition_runner \
  evals/suites/cognition \
  --baselines B0,B1,B2,B3 \
  --storage memory \
  --cognition-mode auto \
  --output artifacts/benchmarks/cognition/report.json \
  --markdown artifacts/benchmarks/cognition/report.md
```

## Run

Raw-only fake baseline:

```bash
PYTHONPATH=evals/src python3 -m quipu_evals.runner \
  evals/suites/quipu_synthetic.yaml \
  --output artifacts/evals/q0-results.json \
  --manifest artifacts/evals/q0-manifest.json
```

Core runtime baseline:

```bash
PYTHONPATH=evals/src python3 -m quipu_evals.core_runner \
  evals/suites/quipu_synthetic.yaml \
  --strict \
  --output artifacts/evals/core-results.json \
  --manifest artifacts/evals/core-manifest.json
```

Lattice-backed core baseline:

```bash
PYTHONPATH=evals/src python3 -m quipu_evals.core_runner \
  evals/suites/quipu_synthetic.yaml \
  --storage lattice \
  --lattice-include /path/to/latticedb/include \
  --lattice-lib /path/to/latticedb/lib \
  --strict \
  --output artifacts/evals/lattice-results.json \
  --manifest artifacts/evals/lattice-manifest.json
```

The manifest is a compact, machine-readable summary with suite identity,
baseline, pass/fail status, metrics, and result artifact paths. The full result
JSON keeps per-query grades and forgetting checks.

## Benchmark Report

Run all current synthetic baselines and write a markdown summary:

```bash
PYTHONPATH=evals/src python3 -m quipu_evals.benchmarks \
  evals/suites/quipu_synthetic.yaml \
  --include-lattice \
  --lattice-include /path/to/latticedb/include \
  --lattice-lib /path/to/latticedb/lib \
  --markdown docs/benchmark-results.md
```

The report is intentionally scoped as a synthetic smoke benchmark.

## External Smoke

Run the LoCoMo-shaped smoke fixture:

```bash
PYTHONPATH=evals/src python3 -m quipu_evals.benchmarks \
  --external-benchmark locomo \
  --output-dir artifacts/benchmarks/locomo-smoke \
  --report artifacts/benchmarks/locomo-smoke/report.json \
  --markdown artifacts/benchmarks/locomo-smoke/report.md
```

This validates the external scenario format and artifact pipeline without model
keys. It is not a publishable LoCoMo benchmark result.

Run a local copy of the real SNAP LoCoMo file:

```bash
just benchmark-locomo-full /path/to/locomo10.json
```

Or let the harness download `data/locomo10.json` into the ignored dataset cache:

```bash
just benchmark-locomo-download
```

Run the LongMemEval smoke fixture:

```bash
just benchmark-longmemeval-smoke
```

Run the handwritten synthesis lab before full LongMemEval reruns:

```bash
just benchmark-synthesis-lab-retrieval
just benchmark-synthesis-lab-answer
```

Analyze failed answer runs:

```bash
PYTHONPATH=evals/src python3 -m quipu_evals.analyze_answer_failures \
  artifacts/benchmarks/synthesis-lab-answer \
  --suite evals/suites/external/longmemeval_synthesis_lab.yaml \
  --markdown-output artifacts/benchmarks/synthesis-lab-answer/failures.md
```

Or download the official cleaned LongMemEval oracle split from Hugging Face:

```bash
just benchmark-longmemeval-download
```

Full runs require LatticeDB paths through `LATTICE_INCLUDE` and `LATTICE_LIB_DIR`
or `LATTICE_LIB_PATH`. They return successfully after producing artifacts even
when benchmark answers fail; failed answers are benchmark results, not harness
errors.

Set `QUIPU_CORE_RETRIEVAL_MODE=hybrid` or pass `--core-retrieval-mode hybrid`
to force the core runtime benchmark through semantic+lexical retrieval. With
`QUIPU_EMBEDDING_PROVIDER=openrouter`, the runtime defaults to hybrid retrieval.

## Planned External Adapters

- MemoryAgentBench
