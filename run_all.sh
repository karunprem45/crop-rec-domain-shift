#!/usr/bin/env bash
# Reproduce the whole project. Each step caches its outputs; delete
# data/processed or results/oof to force a step to recompute.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
if [ ! -x "$PY" ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
fi
$PY scripts/00_download.py
$PY scripts/01_lucas_points.py
$PY scripts/02_soil_features.py
$PY scripts/03_climate_features.py
$PY scripts/04_image_features.py
$PY -W ignore scripts/05_task_a.py
$PY -W ignore scripts/06_task_b.py
$PY -W ignore scripts/06b_task_b_ablation.py
$PY scripts/07_combination_abstention.py
$PY scripts/08_figures.py
$PY scripts/fig_segmentation.py
$PY scripts/09_latex_tables.py
(cd report && latexmk -pdf -interaction=nonstopmode report.tex >/dev/null && cp report.pdf TPG14-EECE5644_2026Fall_Term_Project_Report.pdf && echo "report built: report/TPG14-EECE5644_2026Fall_Term_Project_Report.pdf")
