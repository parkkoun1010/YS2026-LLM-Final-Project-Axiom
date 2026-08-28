#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.local_model_structure_induction_experiment \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v60_local_model_structure_induction}" \
  "$@"
