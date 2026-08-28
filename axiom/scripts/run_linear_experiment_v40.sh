#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.api_readiness_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v40_external_api_readiness}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v40_external_api_readiness}" \
  --runner "${RUNNER:-local}" \
  "$@"
