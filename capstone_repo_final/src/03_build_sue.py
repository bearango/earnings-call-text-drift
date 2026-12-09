"""Step 3: seasonal-random-walk SUE from reported EPS (Bernard-Thomas style, no analyst forecasts).
dEPS_q = EPS_q - EPS_(q-4), both taken from the SAME filing so stock splits cancel.
Q4 = fiscal-year change minus Q1..Q3 changes. SUE = dEPS / std of the previous 8 dEPS values.
Output: data/interim/sue.parquet (matched to calls using only information known at the call)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from config import *

d = pd.read_parquet(INTERIM / "eps_raw.parquet")
# prefer diluted; fall back to basic when a symbol has no diluted data
has_dil = d[d.tag == "EarningsPerShareDiluted"].symbol.unique()
d = d[(d.tag == "EarningsPerShareDiluted") | (~d.symbol.isin(has_dil))].copy()
d = d.sort_values("filed").drop_duplicates(["symbol", "accn", "start", "end"], keep="first")

def yoy(g, dur_lo, dur_hi):
    cur = g[(g.dur >= dur_lo) & (g.dur <= dur_hi)]
    res = []
    for _, r in cur.iterrows():
        prev = cur[(abs((r.end - cur.end).dt.days - 365) <= 12)]
        if len(prev):
            p = prev.iloc[0]
            res.append((r.symbol, r.end, r.val - p.val, r.val, r.filed, r.accn))
    return res

q_rows, fy_rows = [], []
for (sym, accn), g in d.groupby(["symbol", "accn"], sort=False):
    q_rows += yoy(g, 80, 100)
    fy_rows += yoy(g, 350, 380)
q = pd.DataFrame(q_rows, columns=["symbol", "end", "d_eps", "eps", "filed", "accn"]).sort_values("filed").drop_duplicates(["symbol", "end"])
fy = pd.DataFrame(fy_rows, columns=["symbol", "end", "d_fy", "eps_fy", "filed", "accn"]).sort_values("filed").drop_duplicates(["symbol", "end"])
q4 = []
for _, r in fy.iterrows():
    qs = q[(q.symbol == r.symbol) & (q.end < r.end - pd.Timedelta(days=20)) & (q.end > r.end - pd.Timedelta(days=300))].sort_values("end")
    if len(qs) >= 3:
        qs = qs.iloc[-3:]
        q4.append((r.symbol, r.end, r.d_fy - qs.d_eps.sum(), np.nan, r.filed, r.accn))
q4 = pd.DataFrame(q4, columns=q.columns)
e = pd.concat([q, q4]).sort_values(["symbol", "end"]).reset_index(drop=True)
e["sigma"] = e.groupby("symbol").d_eps.transform(lambda s: s.shift(1).rolling(8, min_periods=4).std())
e["sue"] = e.d_eps / e.sigma.replace(0, np.nan)
e = e[["symbol", "end", "d_eps", "sigma", "sue"]].rename(columns={"end": "period_end"})
ev = pd.read_parquet(INTERIM / "events.parquet", columns=["symbol", "call_dt"])
ev["cd"] = ev.call_dt.dt.normalize()
m = []
for s, g in ev.groupby("symbol"):
    eg = e[e.symbol == s].sort_values("period_end")
    if eg.empty: continue
    g = g.sort_values("cd")
    mm = pd.merge_asof(g, eg.assign(key=eg.period_end + pd.Timedelta(days=3)).sort_values("key"), left_on="cd", right_on="key",
                       direction="backward", tolerance=pd.Timedelta(days=150))
    m.append(mm)
out = pd.concat(m)
out = out[["symbol_x", "call_dt", "period_end", "d_eps", "sigma", "sue"]].rename(columns={"symbol_x": "symbol"})
out.to_parquet(INTERIM / "sue.parquet")
print(out.shape, out.sue.notna().mean(), out.sue.describe().to_dict())
