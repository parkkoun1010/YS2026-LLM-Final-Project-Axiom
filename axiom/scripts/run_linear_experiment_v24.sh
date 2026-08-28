#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.final_consistency_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v24_final_consistency_check}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v24_final_consistency_check}" \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  "$@"
