#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.context_window_structure_proposal_experiment \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v61_context_window_structure_proposal}" \
  "$@"
