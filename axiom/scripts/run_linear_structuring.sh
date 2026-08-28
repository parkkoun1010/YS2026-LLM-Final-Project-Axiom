#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=axiom/src python3 -m axiom.linear_structuring --strategy all
