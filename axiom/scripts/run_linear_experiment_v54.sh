#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.web_top1_audit_experiment \
  --output-dir axiom/runs/linear_axiom_v54_broad_web_top1_audit \
  --experiment-id linear_axiom_v54_broad_web_top1_audit \
  "$@"
