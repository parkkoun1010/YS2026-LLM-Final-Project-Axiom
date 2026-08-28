#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python -m axiom.holdout_generation_experiment \
  --processed-root axiom/data/processed \
  --retrieval-run-dir axiom/runs/linear_axiom_v15_holdout_hybrid_retrieval \
  --eval-set axiom/data/eval_sets/linear_algebra_v15_holdout_retrieval_v0.jsonl \
  --unsupported-eval-set axiom/data/eval_sets/linear_algebra_v15_holdout_unsupported_v0.jsonl \
  --output-dir axiom/runs/linear_axiom_v15_holdout_generation \
  --experiment-id linear_axiom_v15_holdout_generation \
  --runner "${RUNNER:-local}" \
  "$@"
