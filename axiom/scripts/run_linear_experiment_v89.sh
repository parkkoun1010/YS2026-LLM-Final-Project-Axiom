#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHONPATH=axiom/src python3 -m axiom.web_broad_local_model_audit_experiment "$@"
