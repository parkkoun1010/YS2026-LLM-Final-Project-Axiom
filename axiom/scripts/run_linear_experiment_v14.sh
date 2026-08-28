#!/usr/bin/env bash
set -euo pipefail

python -m axiom.targeted_broad_retry_experiment \
  --v13-run-dir axiom/runs/linear_axiom_v13_broader_generation_stress \
  --processed-root axiom/data/processed \
  --output-dir axiom/runs/linear_axiom_v14_targeted_broad_retry \
  --experiment-id linear_axiom_v14_targeted_broad_retry \
  --runner "${RUNNER:-local}" \
  "$@"
