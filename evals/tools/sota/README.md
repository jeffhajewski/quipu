# Helpers for the SOTA runs

Small scripts used with `quipu_evals.sota_longmemeval` (see
[docs/evals.md](../../../docs/evals.md)) to run the question sets in
`evals/experiments/` and read the results. The record of what they were used
for is [docs/sota-sprint-results.md](../../../docs/sota-sprint-results.md).

They read and write under `artifacts/` (or `$QUIPU_ARTIFACTS`), which is not
in git: run outputs are in `artifacts/sota/<run>/`, with `report.json` and
one file per question in `cases/`. A run is named `TAG-SELECTION-READER`,
for example `it32-order-sota-tr-tune-4o`.

| Script | What it does |
| --- | --- |
| `run_chain.sh READER BINARY TAG SELECTION...` | Runs the harness on each selection, one at a time, with the configuration the sprint uses (background jobs, facts, fact keys, time anchors; budgets 1,024 and 4,096). `READER` is `4o` or `mini`. |
| `compare.py BASE_RUN NEW_RUN [...]` | Correct answers per budget for two runs, and each question that changed. |
| `totals.py BASE_TAG NEW_TAG` | The same over the five sets and both readers, with temporal and other questions apart. |
| `by_type.py TAG [...]` | Accuracy per official question type with 95% intervals, and the estimate for all 500 questions. This feeds the table in the README and `docs/sota-comparison.md`. |
| `context_shape.py TAG` | Size and make-up of the reader context for right and wrong answers. |
| `context_density.py TAG` | Share of the context that is gold evidence, other user text, assistant text and fact lines. |
| `said_order.py RUN [...]` | How often same-day fact lines appear out of the order they were said in. |
| `regen_threads_fixture.py` | Rewrites `protocol/conformance/memory.retrieve.threads.json` from the daemon test's real response. |

Before a run:

- Build a release binary of its own, so that tests rebuilding
  `core/zig-out` cannot swap it under a running eval:
  `cd core && zig build -Doptimize=ReleaseSafe -Denable-lattice=true -Dlattice-include=$LATTICE_INCLUDE -Dlattice-lib=$LATTICE_LIB_DIR --prefix ../artifacts/sota/bin/NAME`
- Set `OPENROUTER_API_KEY`. Each pass of `run_chain.sh` has a spend cap
  ($1.50, then $0.30 for the pass that fills failed rows).
- Run one chain at a time. A row that failed with a provider error is an
  error, not a wrong answer: rerun the chain to fill it. `compare.py` and
  `totals.py` leave such rows out.
- Runs are only comparable answer by answer when their stores have the same
  qids. A change to what `memory.remember` writes renumbers them, the model
  rewrites the summaries, and scores with the smaller reader move by about
  three in 55 with no change in retrieval. Compare gold turns in context
  and the GPT-4o reader in that case.

`context_shape.py` and `context_density.py` need `tiktoken`: run them with
`artifacts/experiments/venv/bin/python` and
`TIKTOKEN_CACHE_DIR=artifacts/experiments/tokenizer-cache`.
