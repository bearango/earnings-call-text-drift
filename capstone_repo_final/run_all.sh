#!/usr/bin/env bash
# Reproduces every table and figure of the manuscript. Needs Python >= 3.11 and internet access.
# Optional: export SEC_USER_AGENT="Your Name your@email" to also build the SUE (earnings surprise) extension (steps 02-03).
set -euo pipefail
cd "$(dirname "$0")"
pip install -r requirements.txt
mkdir -p data/raw/transcripts data/raw/ff5 data/raw/ffmom data/raw/lm
python3 src/download_data.py          # transcripts (1.8 GB), Fama-French factors, Loughran-McDonald dictionary
python3 src/00_symbols.py
python3 src/01_build_events.py        # LM tone features (about 25 min on 2 CPUs)
python3 src/04_returns_car.py         # Yahoo prices + FF5/MOM abnormal returns (uses data/interim/prices.parquet if present: the snapshot used for the results is shipped)
# FinBERT: 6,000 calls are drawn at random (seed 7) and the first 3,000 of them in random order are scored (CPU, about 1 h).
# 2,670 of them fall in the final sample (2006-2025, enough price history). GPU: N_EVENTS=33000 MAX_CALLS=33000 scores everything.
N_EVENTS=6000 MAX_CALLS=3000 python3 src/05_finbert.py
if [ -n "${SEC_USER_AGENT:-}" ]; then python3 src/02_fetch_eps.py && python3 src/03_build_sue.py; fi
python3 src/06_models.py              # models, OOS validation, portfolios, robustness
python3 src/07_figures.py
