#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.distilled_parser_feature_structure_experiment \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v62_distilled_parser_features}" \
  "$@"
