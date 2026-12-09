"""Step 4: prices (Yahoo, adjusted) + Fama-French 5 factors + momentum -> abnormal returns around each call.
Signal date t_sig = first trading day whose CLOSE is after the call ended (call time + CALL_DURATION_H);
a missing / midnight time stamp is treated conservatively (next trading day). Call times are US Eastern (peaks at 8-11h and 17h).
Targets: AR0 = abnormal return on t_sig (reaction, a FEATURE: it uses the close of t_sig);
car_drift = sum of AR over t_sig+LAG+1 .. t_sig+LAG+60 (tradable: position opened at the close of t_sig+LAG, so the
close that produced the features is never used to execute). Betas from FF5+MOM OLS over days t-250..t-30."""
import io, sys, time, zipfile
import numpy as np, pandas as pd, yfinance as yf
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from config import *

def read_ff(zpath, ncols):
    z = zipfile.ZipFile(zpath); txt = z.read(z.namelist()[0]).decode("latin1").splitlines()
    start = next(i for i, l in enumerate(txt) if l.strip()[:8].isdigit() and "," in l)
    rows = []
    for l in txt[start:]:
        p = l.strip().split(",")
        if len(p) < ncols + 1 or not p[0].isdigit() or len(p[0]) != 8: break
        rows.append(p)
    return rows
ff5 = pd.DataFrame(read_ff(FF5_ZIP, 6), columns=["d", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
mom = pd.DataFrame(read_ff(MOM_ZIP, 1), columns=["d", "Mom"])
ff = ff5.merge(mom, on="d"); ff["d"] = pd.to_datetime(ff.d, format="%Y%m%d")
ff = ff.set_index("d").astype(float) / 100.0          # French files are in percent
FCOLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]

syms = sorted(pd.read_parquet(INTERIM / "symbols.parquet").symbol)
cache = INTERIM / "prices.parquet"
parts = sorted(INTERIM.glob("prices_part*.parquet"))      # the shipped snapshot is split in small files (GitHub web upload limit of 25 MB)
if not cache.exists() and parts:
    pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True).to_parquet(cache)
if not cache.exists():
    frames = []
    for i in range(0, len(syms), 40):
        chunk = syms[i:i + 40]
        for attempt in range(4):
            try:
                px = yf.download(chunk, start="2004-06-01", end="2026-06-30", auto_adjust=True, progress=False, threads=False, group_by="column")
                break
            except Exception as e:
                time.sleep(10 * (attempt + 1)); px = None
        if px is None or px.empty: continue
        close = px["Close"]; vol = px["Volume"]
        if isinstance(close, pd.Series): close = close.to_frame(chunk[0]); vol = vol.to_frame(chunk[0])
        l = close.stack().rename("close").to_frame().join(vol.stack().rename("vol")).reset_index()
        l.columns = ["date", "symbol", "close", "vol"]; frames.append(l.dropna(subset=["close"]))
        print("prices", i, len(syms), flush=True); time.sleep(2)
    pd.concat(frames).to_parquet(cache)
P = pd.read_parquet(cache)
close = P.pivot(index="date", columns="symbol", values="close").sort_index()
dvol = (P.assign(dv=P.close * P.vol).pivot(index="date", columns="symbol", values="dv").sort_index())
ret = close.pct_change(fill_method=None)
cal = ff.index

def sig_day(ts):
    d = ts.normalize()
    if ts.hour == 0 and ts.minute == 0: return d + pd.Timedelta(days=1)   # unknown time: next day
    end = ts + pd.Timedelta(hours=CALL_DURATION_H)
    return d if end.hour + end.minute / 60 <= 16.0 else d + pd.Timedelta(days=1)

import os
while not (INTERIM / "events.parquet").exists():   # step 1 may still be running
    time.sleep(20)
ev = pd.read_parquet(INTERIM / "events.parquet")
out = []; PR = []; PA = []; I0 = []
for r in ev.itertuples():
    s = r.symbol
    if s not in ret.columns: continue
    sd = sig_day(r.call_dt)
    i0 = cal.searchsorted(sd)           # first trading day >= sd
    if i0 >= len(cal) - DRIFT_H - LAG - 1 or i0 < EST_WIN[0] + 5: continue
    days = cal[i0 - EST_WIN[0]: i0 + LAG + DRIFT_H + 1]
    rs = ret[s].reindex(days)
    est = slice(0, EST_WIN[0] - EST_WIN[1])
    y = (rs.iloc[est] - ff.RF.reindex(days).iloc[est]).values
    X = ff[FCOLS].reindex(days).iloc[est].values
    ok = ~np.isnan(y) & ~np.isnan(X).any(1)
    if ok.sum() < MIN_EST_OBS: continue
    Xo = np.c_[np.ones(ok.sum()), X[ok]]
    b, *_ = np.linalg.lstsq(Xo, y[ok], rcond=None)
    res_sd = np.std(y[ok] - Xo @ b, ddof=7)
    post = days[EST_WIN[0]:]            # t_sig .. t_sig+LAG+60
    rp = ret[s].reindex(post); fp = ff.reindex(post)
    exp = fp.RF.values + fp[FCOLS].values @ b[1:]          # no alpha in expected return
    ar = (rp.values - exp)
    if np.isnan(ar[0]) or np.isnan(ar[LAG + 1:]).sum() > 10: continue
    a_, b_ = LAG + 1, LAG + DRIFT_H + 1
    PR.append(np.nan_to_num(rp.values[a_:b_] - fp.RF.values[a_:b_]).astype('float32')); PA.append(np.nan_to_num(ar[a_:b_]).astype('float32')); I0.append(i0)
    dv = dvol[s].reindex(days).iloc[:EST_WIN[0] - 5].mean()
    out.append((s, r.call_dt, post[0], ar[0], np.nansum(ar[a_:b_]), np.nansum(ar[a_:a_ + 5]), np.nansum(ar[a_:a_ + 20]), res_sd, dv,
                close[s].reindex(days).iloc[EST_WIN[0] - 1], b[1], np.nansum(rp.values[a_:b_] - fp.RF.values[a_:b_])))
c = pd.DataFrame(out, columns=["symbol", "call_dt", "t_sig", "ar0", "car_drift", "car_5", "car_20", "idio_sd", "dollar_vol", "price", "beta_mkt", "raw_exc_drift"])
c.to_parquet(INTERIM / "car.parquet")
np.savez_compressed(INTERIM / "paths.npz", ret=np.array(PR), ar=np.array(PA), i0=np.array(I0), cal=cal.values.astype("datetime64[D]"))
ff.to_parquet(INTERIM / "ff_daily.parquet")
print(c.shape, c[["ar0", "car_drift"]].describe().to_dict())
