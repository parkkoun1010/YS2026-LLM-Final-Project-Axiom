#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.metadata_ablation_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v25_oracle_blind_metadata_ablation}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v25_oracle_blind_metadata_ablation}" \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  --modes oracle blind \
  "$@"
