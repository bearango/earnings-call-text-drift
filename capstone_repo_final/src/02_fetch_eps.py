"""Step 2: download quarterly diluted EPS (as originally reported) from SEC XBRL 'companyfacts'
for every ticker in events.parquet, and derive year-over-year EPS changes inside each filing
(so stock splits cancel out). Output: data/interim/eps_changes.parquet

Set SEC_USER_AGENT in your environment to 'Your Name your@email' (SEC fair-access policy)."""
import json, os, sys, time, urllib.request
import pandas as pd
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from config import *

UA = os.environ.get("SEC_USER_AGENT", "AI-for-Finance-Capstone student-research")
def get(url):
    for k in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            return json.load(urllib.request.urlopen(req, timeout=60))
        except Exception as e:
            time.sleep(2 * (k + 1)); err = e
    raise err

tick = get("https://www.sec.gov/files/company_tickers.json")
cik = {v["ticker"].upper(): int(v["cik_str"]) for v in tick.values()}
syms = sorted(pd.read_parquet(INTERIM / "symbols.parquet").symbol.tolist())
cache = INTERIM / "sec"; cache.mkdir(exist_ok=True)
out = []
for i, s in enumerate(syms):
    c = cik.get(s.upper().replace(".", "-")) or cik.get(s.upper())
    if c is None: continue
    fp = cache / f"{c}.json"
    if not fp.exists():
        try:
            d = get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json")
        except Exception as e:
            print("skip", s, e, flush=True); continue
        facts = d.get("facts", {}).get("us-gaap", {})
        keep = {k: facts[k]["units"].get("USD/shares", []) for k in ("EarningsPerShareDiluted", "EarningsPerShareBasic") if k in facts}
        fp.write_text(json.dumps(keep)); time.sleep(0.15)
    keep = json.loads(fp.read_text())
    for tag, recs in keep.items():
        for r in recs:
            if "start" not in r or r.get("form") not in ("10-Q", "10-K"): continue
            out.append((s, c, tag, r["start"], r["end"], r["val"], r["filed"], r["accn"], r["form"]))
    if i % 50 == 0: print(i, len(syms), len(out), flush=True)
d = pd.DataFrame(out, columns=["symbol", "cik", "tag", "start", "end", "val", "filed", "accn", "form"])
d["start"] = pd.to_datetime(d.start); d["end"] = pd.to_datetime(d.end); d["filed"] = pd.to_datetime(d.filed)
d["dur"] = (d.end - d.start).dt.days
d.to_parquet(INTERIM / "eps_raw.parquet")
print(d.shape, d.symbol.nunique())
