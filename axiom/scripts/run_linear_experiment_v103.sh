#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.fresh_external_pdf_anchor_web_promotion_experiment "$@"
