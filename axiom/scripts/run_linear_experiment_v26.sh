#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.metadata_ablation_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v26_selective_query_metadata_recovery}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v26_selective_query_metadata_recovery}" \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  --modes blind selective_query \
  "$@"
