#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHONPATH=axiom/src python3 -m axiom.semantic_marker_ocr_robustness_experiment "$@"
