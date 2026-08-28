#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.exercise_anchor_guarded_root_experiment \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v64_exercise_anchor_guarded_root}" \
  "$@"
