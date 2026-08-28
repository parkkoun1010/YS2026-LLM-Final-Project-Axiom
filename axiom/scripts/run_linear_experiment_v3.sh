#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.routed_retrieval_experiment \
  --experiment-id linear_axiom_v3_exact_metadata_routed_sparse \
  --output-dir axiom/runs/linear_axiom_v3_exact_metadata_routed_sparse \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  --top-k 5 \
  --candidate-k 50 \
  --exact-metadata-first
