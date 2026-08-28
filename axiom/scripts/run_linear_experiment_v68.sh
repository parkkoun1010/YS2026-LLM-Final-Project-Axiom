#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.natural_web_query_audit_experiment \
  --output-dir axiom/runs/linear_axiom_v68_natural_web_query_audit \
  --experiment-id linear_axiom_v68_natural_web_query_audit \
  "$@"
