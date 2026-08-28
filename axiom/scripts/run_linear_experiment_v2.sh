#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.routed_retrieval_experiment \
  --experiment-id linear_axiom_v2_source_routed_sparse \
  --output-dir axiom/runs/linear_axiom_v2_source_routed_sparse \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  --top-k 5 \
  --candidate-k 50
