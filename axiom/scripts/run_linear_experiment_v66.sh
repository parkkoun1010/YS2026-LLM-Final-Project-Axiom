#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.web_presentation_audit_experiment \
  --output-dir axiom/runs/linear_axiom_v66_web_presentation_audit \
  --experiment-id linear_axiom_v66_web_presentation_audit \
  "$@"
