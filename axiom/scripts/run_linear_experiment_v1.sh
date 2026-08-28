#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.retrieval_experiment \
  --experiment-id linear_axiom_v1_sparse_retrieval \
  --output-dir axiom/runs/linear_axiom_v1_sparse_retrieval \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  --top-k 5
