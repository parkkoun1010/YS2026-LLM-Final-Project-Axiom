#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python}"

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.frozen_query_holdout_generation_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v39_operational_timed_registry}" \
  --retrieval-run-dir "${RETRIEVAL_RUN_DIR:-axiom/runs/linear_axiom_v30_fresh_holdout_retrieval}" \
  --retrieval-strategy "${RETRIEVAL_STRATEGY:-source_routed_hybrid_graph_metadata_exact_metadata}" \
  --eval-set "${EVAL_SET:-axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl}" \
  --unsupported-eval-set "${UNSUPPORTED_EVAL_SET:-axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_unsupported_v0.jsonl}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v39_operational_timed_registry}" \
  --runner "${RUNNER:-local}" \
  --modes registry_query \
  --contexts clean same_source_noise cross_source_noise \
  "$@"
