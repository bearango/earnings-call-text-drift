"""Step 5: FinBERT sentence scores on a random, reproducible sample of calls (CPU-friendly).
For each sampled call we score N_PREP random sentences from the prepared remarks and N_QA from the Q&A
(8-60 words). Score = P(positive) - P(negative). Use N_EVENTS=None and a GPU (Colab) for the full sample.
Resumable: chunks are written to data/interim/finbert/."""
import os, re, sys, random
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from config import *

N_EVENTS = int(os.environ.get("N_EVENTS", 6000)); MAX_CALLS = int(os.environ.get("MAX_CALLS", 3000)); N_PREP = 12; N_QA = 13; CHUNK = 250
QA = re.compile(r"(?i)(first question|begin the question|begin the q&a|start the question|open (?:it |the call |the line[s]? )?(?:up )?(?:for|to) questions|question-and-answer session\.? ?\[?operator|now (?:open|begin|take))")
SPK = re.compile(r"^[A-Z][A-Za-z.'’\- ]{1,40}:\s*")
ev = pd.read_parquet(INTERIM / "events.parquet")
ev = ev[ev.has_split & (ev.year >= 2006)]
if N_EVENTS: ev = ev.sample(N_EVENTS, random_state=SEED)
keys = set(zip(ev.symbol, ev.call_dt.dt.strftime("%Y-%m-%d %H:%M:%S")))
out_dir = INTERIM / "finbert"; out_dir.mkdir(exist_ok=True)

def sents(text, k, rng):
    ss = [SPK.sub("", s).strip() for s in re.split(r"(?<=[.!?])\s+", text)]
    ss = [s for s in ss if 8 <= len(s.split()) <= 60]
    return rng.sample(ss, min(k, len(ss)))

# 1) collect sentences for sampled events (one scan of the parquet)
cache = out_dir / "sampled_sentences.parquet"
if not cache.exists():
    rng = random.Random(SEED); rows = []
    f = pq.ParquetFile(TRANSCRIPTS)
    for b in f.iter_batches(batch_size=100, columns=["symbol", "date", "content"]):
        for r in b.to_pylist():
            if (r["symbol"], r["date"]) not in keys: continue
            c = r["content"]; m = QA.search(c, 4000)
            if not m: continue
            for sec, txt, k in (("prep", c[:m.start()], N_PREP), ("qa", c[m.start():], N_QA)):
                for s in sents(txt, k, rng): rows.append((r["symbol"], r["date"], sec, s))
    pd.DataFrame(rows, columns=["symbol", "call_dt", "section", "text"]).to_parquet(cache)
S = pd.read_parquet(cache); print("sentences", len(S), flush=True)

# 2) score
torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained("ProsusAI/finbert"); model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()
model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)   # int8: ~2x faster on CPU
lab = model.config.id2label; ip = [k for k, v in lab.items() if v == "positive"][0]; ineg = [k for k, v in lab.items() if v == "negative"][0]
calls = S[["symbol", "call_dt"]].drop_duplicates().sample(frac=1, random_state=SEED).reset_index(drop=True).iloc[:MAX_CALLS]   # random order, capped for CPU
for ci in range(0, len(calls), CHUNK):
    fp = out_dir / f"scores_{ci:06d}.parquet"
    if fp.exists(): continue
    sub = S.merge(calls.iloc[ci:ci + CHUNK], on=["symbol", "call_dt"])
    sub = sub.assign(nw=sub.text.str.split().str.len()).sort_values("nw").reset_index(drop=True)   # length-sorted batches: less padding
    sc = []
    with torch.no_grad():
        for i in range(0, len(sub), 32):
            x = tok(sub.text.iloc[i:i + 32].tolist(), return_tensors="pt", padding=True, truncation=True, max_length=64)
            p = torch.softmax(model(**x).logits, -1).numpy(); sc.append(np.c_[p[:, ip], p[:, ineg]])
    sc = np.vstack(sc); sub = sub.assign(p_pos=sc[:, 0], p_neg=sc[:, 1]).drop(columns=["text", "nw"])
    sub.to_parquet(fp); print("chunk", ci, len(calls), flush=True)

# 3) aggregate per call
Z = pd.concat([pd.read_parquet(p) for p in sorted(out_dir.glob("scores_*.parquet"))])
Z["s"] = Z.p_pos - Z.p_neg
g = Z.groupby(["symbol", "call_dt", "section"]).agg(s=("s", "mean"), neg=("p_neg", "mean")).unstack("section")
g.columns = [f"fb_{a}_{b}" for a, b in g.columns]
a = Z.groupby(["symbol", "call_dt"]).agg(fb_all_s=("s", "mean"), fb_all_neg=("p_neg", "mean"), fb_n=("s", "size"))
res = g.join(a).reset_index(); res["call_dt"] = pd.to_datetime(res.call_dt)
res.to_parquet(INTERIM / "finbert_scores.parquet"); print(res.shape)
