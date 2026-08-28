#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.production_guarded_web_default_experiment \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v59_production_guarded_web_default}" \
  "$@"
