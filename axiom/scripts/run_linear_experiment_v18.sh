#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python -m axiom.holdout_generation_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v18_statement_aware_generation}" \
  --retrieval-run-dir "${RETRIEVAL_RUN_DIR:-axiom/runs/linear_axiom_v16_graph_metadata_retrieval_strong}" \
  --retrieval-strategy "${RETRIEVAL_STRATEGY:-source_routed_hybrid_graph_metadata_exact_metadata}" \
  --eval-set "${EVAL_SET:-axiom/data/eval_sets/linear_algebra_v15_holdout_retrieval_v0.jsonl}" \
  --unsupported-eval-set "${UNSUPPORTED_EVAL_SET:-axiom/data/eval_sets/linear_algebra_v15_holdout_unsupported_v0.jsonl}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v18_statement_aware_generation}" \
  --runner "${RUNNER:-local}" \
  "$@"
