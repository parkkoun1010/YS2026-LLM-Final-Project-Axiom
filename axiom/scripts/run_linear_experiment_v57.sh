#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.caption_table_structure_benchmark_experiment \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v57_caption_table_structure_benchmark}" \
  "$@"
