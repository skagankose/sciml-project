#!/bin/bash
# Rebuild the reports' figures (final: reports/figures/final/; mid-project: reports/earlier_submissions/figures/) from the pulled outputs, at their printed size.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python scripts/findings.py > /dev/null      # runs.csv and the evaluated-run list the figures read
.venv/bin/python scripts/report_figures.py           # mid-project report: reports/earlier_submissions/figures/
.venv/bin/python scripts/final_figures.py            # final report: reports/figures/final/
