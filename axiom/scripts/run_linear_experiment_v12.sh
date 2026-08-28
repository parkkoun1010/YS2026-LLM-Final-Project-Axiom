#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.strict_audit_experiment \
  --experiment-id linear_axiom_v12_strict_support_audit \
  --v11-run-dir axiom/runs/linear_axiom_v11_constraint_aware_retry \
  --strict-label-set axiom/data/eval_sets/linear_algebra_v11_strict_audit_v0.jsonl \
  --output-dir axiom/runs/linear_axiom_v12_strict_support_audit \
  --runner "${LINEAR_AXIOM_RUNNER:-local}"
