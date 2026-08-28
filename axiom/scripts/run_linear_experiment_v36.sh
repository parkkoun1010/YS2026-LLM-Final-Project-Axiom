#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.auto_registry_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v36_auto_registry_benchmark}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v36_auto_registry_benchmark}" \
  --runner "${RUNNER:-local}" \
  "$@"
