#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHONPATH=axiom/src python3 -m axiom.free_generator_comparison_experiment "$@"
