#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.web_answer_focus_audit_experiment \
  --output-dir axiom/runs/linear_axiom_v67_web_answer_focus_audit \
  --experiment-id linear_axiom_v67_web_answer_focus_audit \
  "$@"
