"""Shared paths and constants for the capstone pipeline."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
for p in (INTERIM, PROC, RESULTS, FIGS):
    p.mkdir(parents=True, exist_ok=True)

TRANSCRIPTS = RAW / "transcripts" / "part-0.parquet"
LM_DICT = RAW / "lm" / "LM_MasterDictionary.csv"
FF5_ZIP = RAW / "ff5" / "ff5_daily.zip"
MOM_ZIP = RAW / "ffmom" / "mom_daily.zip"

CALL_DURATION_H = 1.0      # assumed length of a call (hours): signal known at call end
EST_WIN = (250, 30)        # beta estimation window: from t-250 to t-30 trading days
MIN_EST_OBS = 150
DRIFT_H = 60               # holding / drift window in trading days
SEED = 7
LAG = 1                    # execution lag: position opened at the CLOSE of signal day + LAG (the signal uses the close of the signal day itself)
RANK_WIN_DAYS = 730        # features are ranked against events of the previous 2 years only (strictly earlier signal days)
RANK_MIN = 60              # minimum number of past events needed for a rank (else neutral rank 0)
TRAIN_END_YEAR = 2011      # test years start in 2012; data-dependent constants (winsorising limits, position size) use <= this year only
