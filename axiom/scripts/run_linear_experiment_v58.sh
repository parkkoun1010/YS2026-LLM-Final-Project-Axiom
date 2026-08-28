#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.guarded_metadata_suppression_experiment \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v58_guarded_metadata_suppression}" \
  "$@"
