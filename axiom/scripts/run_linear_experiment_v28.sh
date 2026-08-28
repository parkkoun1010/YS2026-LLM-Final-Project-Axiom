#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.query_recovery_generation_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v28_expanded_query_generation_recovery}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v28_expanded_query_generation_recovery}" \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  --modes selective_query expanded_query \
  "$@"
