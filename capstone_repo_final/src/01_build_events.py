"""Step 1: read transcripts in batches, compute Loughran-McDonald tone features
(full call, prepared remarks, Q&A) and the call timestamp. Output: data/interim/events.parquet"""
import re, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from config import *

lm = pd.read_csv(LM_DICT, usecols=["Word", "Negative", "Positive", "Uncertainty"])
lm["Word"] = lm["Word"].str.upper()
NEG = set(lm.loc[lm.Negative > 0, "Word"]); POS = set(lm.loc[lm.Positive > 0, "Word"])
UNC = set(lm.loc[lm.Uncertainty > 0, "Word"])
TOK = re.compile(r"[A-Za-z]+")
# Q&A start: operator hands over to questions (searched only after the first 4,000 characters)
QA = re.compile(r"(?i)(first question|begin the question|begin the q&a|start the question|open (?:it |the call |the line[s]? )?(?:up )?(?:for|to) questions|question-and-answer session\.? ?\[?operator|now (?:open|begin|take))")

def tone(text):
    toks = TOK.findall(text.upper()); n = len(toks)
    if n == 0: return (0, np.nan, np.nan, np.nan, np.nan)
    neg = sum(t in NEG for t in toks); pos = sum(t in POS for t in toks); unc = sum(t in UNC for t in toks)
    return (n, neg / n, pos / n, unc / n, (pos - neg) / max(pos + neg, 1))

rows = []
f = pq.ParquetFile(TRANSCRIPTS)
for i, b in enumerate(f.iter_batches(batch_size=100, columns=["symbol", "year", "quarter", "date", "content"])):
    for r in b.to_pylist():
        c = r["content"] or ""
        if len(c) < 5000 or not r["date"]: continue
        m = QA.search(c, 4000)
        split = m.start() if m and m.start() < 0.9 * len(c) else None
        full = tone(c)
        prep = tone(c[:split]) if split else (np.nan,) * 5
        qa = tone(c[split:]) if split else (np.nan,) * 5
        rows.append((r["symbol"], r["year"], r["quarter"], r["date"], len(c), split is not None) + full + prep + qa)
    if i % 20 == 0: print("batch", i, len(rows), flush=True)
cols = ["symbol", "year", "quarter", "call_dt", "n_chars", "has_split"]
for k in ("full", "prep", "qa"):
    cols += [f"{k}_{x}" for x in ("nwords", "neg", "pos", "unc", "tone")]
df = pd.DataFrame(rows, columns=cols)
df["call_dt"] = pd.to_datetime(df["call_dt"])
df = df.drop_duplicates(["symbol", "call_dt"]).sort_values(["symbol", "call_dt"]).reset_index(drop=True)
df.to_parquet(INTERIM / "events.parquet")
print(df.shape, df.has_split.mean(), df.call_dt.dt.hour.value_counts().head(8).to_dict())
