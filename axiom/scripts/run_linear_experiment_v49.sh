#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.web_qa_evaluation_experiment \
  --output-dir axiom/runs/linear_axiom_v49_web_qa_evaluation \
  --experiment-id linear_axiom_v49_web_qa_evaluation \
  --runner local
