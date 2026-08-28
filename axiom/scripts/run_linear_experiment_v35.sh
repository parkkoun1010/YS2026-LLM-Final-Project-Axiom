#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.document_parse_benchmark_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v35_document_parse_style_benchmark}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v35_document_parse_style_benchmark}" \
  --runner "${RUNNER:-local}" \
  "$@"
