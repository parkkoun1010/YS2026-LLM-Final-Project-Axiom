#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.fresh_external_pdf_web_surface_experiment "$@"
