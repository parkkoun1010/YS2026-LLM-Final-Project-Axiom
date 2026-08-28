#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.human_audit_snapshot_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v23_human_audit_snapshot}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v23_human_audit_snapshot}" \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  "$@"
