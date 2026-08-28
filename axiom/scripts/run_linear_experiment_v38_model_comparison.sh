#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python}"
RUNNER_VALUE="${RUNNER:-gpu_server}"
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-axiom/runs/linear_axiom_v38_model_comparison}"
MODELS=(${MODELS:-"Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct"})

for MODEL_ID in "${MODELS[@]}"; do
  SAFE_MODEL="${MODEL_ID//\//__}"
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.frozen_query_holdout_generation_experiment \
    --experiment-id "linear_axiom_v38_model_comparison_${SAFE_MODEL}" \
    --retrieval-run-dir "${RETRIEVAL_RUN_DIR:-axiom/runs/linear_axiom_v30_fresh_holdout_retrieval}" \
    --retrieval-strategy "${RETRIEVAL_STRATEGY:-source_routed_hybrid_graph_metadata_exact_metadata}" \
    --eval-set "${EVAL_SET:-axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl}" \
    --unsupported-eval-set "${UNSUPPORTED_EVAL_SET:-axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_unsupported_v0.jsonl}" \
    --output-dir "${BASE_OUTPUT_DIR}/${SAFE_MODEL}" \
    --runner "$RUNNER_VALUE" \
    --model-id "$MODEL_ID" \
    --modes registry_query \
    --contexts clean \
    "$@"
done
