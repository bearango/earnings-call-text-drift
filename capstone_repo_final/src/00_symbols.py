"""Step 0: list of tickers in the transcript dataset (reads one column only)."""
import sys, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from config import *
s = pq.read_table(TRANSCRIPTS, columns=["symbol"]).to_pandas().symbol.drop_duplicates().sort_values()
s.to_frame().to_parquet(INTERIM / "symbols.parquet"); print(len(s))
