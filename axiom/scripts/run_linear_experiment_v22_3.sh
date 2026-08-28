#!/usr/bin/env bash
set -euo pipefail

OUTPUT_PREFIX="${OUTPUT_PREFIX:-axiom/runs/linear_axiom_v22_3_adaptive_graph_routing_threshold_validation}"
EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-linear_axiom_v22_3_adaptive_graph_routing_threshold_validation}"

THRESHOLDS="${GRAPH_CONFIDENCE_THRESHOLDS:-1.0 0.8 0.5 0.2 0.0}"

for threshold in ${THRESHOLDS}; do
  safe_threshold="${threshold//./_}"
  output_dir="${OUTPUT_PREFIX}_${safe_threshold}"
  experiment_id="${EXPERIMENT_PREFIX}_${safe_threshold}"

  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.graph_metadata_retrieval_experiment \
    --experiment-id "${experiment_id}" \
    --eval-set "${EVAL_SET:-axiom/data/eval_sets/linear_algebra_v19_unseen_holdout_retrieval_v0.jsonl}" \
    --output-dir "${output_dir}" \
    --runner "${LINEAR_AXIOM_RUNNER:-local}" \
    --top-k "${TOP_K:-5}" \
    --candidate-k "${CANDIDATE_K:-200}" \
    --graph-routing-mode adaptive \
    --graph-confidence-threshold "${threshold}" \
    --graph-direct-weight "${GRAPH_DIRECT_WEIGHT:-0.30}" \
    --graph-title-weight "${GRAPH_TITLE_WEIGHT:-0.30}" \
    --graph-neighbor-weight "${GRAPH_NEIGHBOR_WEIGHT:-0.00}" \
    --model-name "${LINEAR_AXIOM_DENSE_MODEL:-sentence-transformers/all-MiniLM-L6-v2}" \
    --device "${LINEAR_AXIOM_DEVICE:-cpu}" \
    --batch-size "${BATCH_SIZE:-32}" \
    "$@"
done
