#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python -m axiom.graph_metadata_retrieval_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v16_graph_metadata_retrieval}" \
  --eval-set "${EVAL_SET:-axiom/data/eval_sets/linear_algebra_v15_holdout_retrieval_v0.jsonl}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v16_graph_metadata_retrieval}" \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  --top-k "${TOP_K:-5}" \
  --candidate-k "${CANDIDATE_K:-50}" \
  --model-name "${LINEAR_AXIOM_DENSE_MODEL:-sentence-transformers/all-MiniLM-L6-v2}" \
  --device "${LINEAR_AXIOM_DEVICE:-cuda}" \
  --batch-size "${BATCH_SIZE:-32}" \
  "$@"
