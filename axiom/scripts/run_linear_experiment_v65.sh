#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.production_guarded_web_default_experiment \
  --expected-guarded-root "${EXPECTED_GUARDED_ROOT:-axiom/data/processed_exercise_anchor_guard_v0}" \
  --processed-root "${PROCESSED_ROOT:-axiom/data/processed_exercise_anchor_guard_v0}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v65_production_exercise_anchor_default}" \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v65_production_exercise_anchor_default}" \
  "$@"
