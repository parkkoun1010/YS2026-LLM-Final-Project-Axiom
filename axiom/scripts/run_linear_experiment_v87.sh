#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHONPATH=axiom/src python3 -m axiom.web_local_model_scaffold_audit_experiment "$@"
