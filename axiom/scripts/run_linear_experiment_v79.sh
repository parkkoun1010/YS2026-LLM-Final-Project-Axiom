#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHONPATH=axiom/src python3 -m axiom.natural_web_query_audit_experiment \
  --output-dir axiom/runs/linear_axiom_v79_anchor_guard_broad_web_regression_v68 \
  --experiment-id linear_axiom_v79_anchor_guard_broad_web_regression_v68 \
  "$@"
