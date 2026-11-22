#!/bin/zsh
# run_chain.sh READER BINARY TAG SELECTION...
#
# Runs the SOTA harness on each selection in turn (one run at a time), twice: the second pass only
# fills rows that failed. READER is "4o" or "mini". BINARY names a release build under
# artifacts/sota/bin/BINARY/bin/quipu (build it with `zig build --prefix`, so that SDK tests rebuilding
# core/zig-out cannot swap the binary under a running eval). Runs are named TAG-SELECTION-READER and
# land in artifacts/sota/. Needs OPENROUTER_API_KEY; each pass has a spend cap.
#
#   evals/tools/sota/run_chain.sh mini lattice18-order it32-order sota-tr-tune sota-dev
cd "${0:A:h}/../../.." || exit 1
export QUIPU_ARTIFACTS=${QUIPU_ARTIFACTS:-$PWD/artifacts} PYTHONPATH=evals/src
export TIKTOKEN_CACHE_DIR=$QUIPU_ARTIFACTS/experiments/tokenizer-cache
PY=$QUIPU_ARTIFACTS/experiments/venv/bin/python
A=$QUIPU_ARTIFACTS
READER=$1; BIN=$2; TAG=$3; shift 3
case $READER in
  4o) G="--reader-model openai/gpt-4o-2024-08-06" ;;
  mini) G="--reader-model openai/gpt-4o-mini-2024-07-18" ;;
  *) echo "READER must be 4o or mini" >&2; exit 2 ;;
esac
run() {  # name, cap, selection, extra args...
  local name=$1 cap=$2 sel=$3; shift 3
  $PY -m quipu_evals.sota_longmemeval run --daemon-binary $A/sota/bin/$BIN/bin/quipu --selection evals/experiments/$sel-selection.json --run-name $name --budgets 1024,4096 \
    --workers 3 --lattice --embedding-provider-via-proxy "$@" --max-spend-usd $cap >> $A/sota/$name.log 2>&1
  echo "$name pass exit=$? $(date +%H:%M:%S)"
}
J="--extract --consolidate --answer-option factKeys=true --answer-option facts=true --answer-option timeAnchors=true"
for sel in "$@"; do
  run $TAG-$sel-$READER 1.5 $sel ${=G} ${=J}
  run $TAG-$sel-$READER 0.3 $sel ${=G} ${=J}
done
echo "chain done $(date +%H:%M:%S)"
