#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python -m axiom.holdout_generation_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v19_unseen_holdout_generation}" \
  --retrieval-run-dir "${RETRIEVAL_RUN_DIR:-axiom/runs/linear_axiom_v19_unseen_holdout_retrieval}" \
  --retrieval-strategy "${RETRIEVAL_STRATEGY:-source_routed_hybrid_graph_metadata_exact_metadata}" \
  --eval-set "${EVAL_SET:-axiom/data/eval_sets/linear_algebra_v19_unseen_holdout_retrieval_v0.jsonl}" \
  --unsupported-eval-set "${UNSUPPORTED_EVAL_SET:-axiom/data/eval_sets/linear_algebra_v19_unseen_holdout_unsupported_v0.jsonl}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v19_unseen_holdout_generation}" \
  --runner "${RUNNER:-local}" \
  "$@"
