#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.external_claim_decomposition_guard_experiment "$@"
