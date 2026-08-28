#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.adaptive_graph_policy_experiment \
  --experiment-id "${EXPERIMENT_ID:-linear_axiom_v22_4_adaptive_graph_policy_selection}" \
  --output-dir "${OUTPUT_DIR:-axiom/runs/linear_axiom_v22_4_adaptive_graph_policy_selection}" \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  "$@"
