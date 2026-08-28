#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python -m axiom.graph_metadata_retrieval_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v19_unseen_holdout_retrieval}" \
  --eval-set "${EVAL_SET:-axiom/data/eval_sets/linear_algebra_v19_unseen_holdout_retrieval_v0.jsonl}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v19_unseen_holdout_retrieval}" \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  --top-k "${TOP_K:-5}" \
  --candidate-k "${CANDIDATE_K:-200}" \
  --graph-direct-weight "${GRAPH_DIRECT_WEIGHT:-0.30}" \
  --graph-title-weight "${GRAPH_TITLE_WEIGHT:-0.30}" \
  --graph-neighbor-weight "${GRAPH_NEIGHBOR_WEIGHT:-0.00}" \
  --model-name "${LINEAR_AXIOM_DENSE_MODEL:-sentence-transformers/all-MiniLM-L6-v2}" \
  --device "${LINEAR_AXIOM_DEVICE:-cuda}" \
  --batch-size "${BATCH_SIZE:-32}" \
  "$@"
