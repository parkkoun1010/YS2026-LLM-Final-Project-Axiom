#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python -m axiom.frozen_query_holdout_generation_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v33_disambiguated_registry_fresh_holdout}" \
  --retrieval-run-dir "${RETRIEVAL_RUN_DIR:-axiom/runs/linear_axiom_v30_fresh_holdout_retrieval}" \
  --retrieval-strategy "${RETRIEVAL_STRATEGY:-source_routed_hybrid_graph_metadata_exact_metadata}" \
  --eval-set "${EVAL_SET:-axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl}" \
  --unsupported-eval-set "${UNSUPPORTED_EVAL_SET:-axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_unsupported_v0.jsonl}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v33_disambiguated_registry_fresh_holdout}" \
  --runner "${RUNNER:-local}" \
  --modes registry_query \
  --contexts clean same_source_noise cross_source_noise \
  "$@"
