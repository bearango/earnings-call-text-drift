"""Step 6: models, expanding-window OOS validation (95-day embargo), event portfolios with costs, robustness.
Target: car_drift = abnormal return (FF5+MOM) over days LAG+1..LAG+60 after the signal day t_sig; the position is opened at the close of t_sig+LAG.
No look-ahead: features are ranked against PAST events only (trailing window), position size is a constant fixed from pre-test data,
winsorising limits and thresholds come from training/past data, entry is one day after the close that produced the features.
Benchmark ladder:  L0 zero | L1 EAR+controls | L2 L1+LM tone | L3 L1+FinBERT (subsample) | L4 LightGBM on all."""
import json, sys, warnings
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, ElasticNet
import lightgbm as lgb
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from config import *
warnings.filterwarnings("ignore")
rng = np.random.default_rng(SEED)
KEY = {}

# ------------------------------------------------------------------ data
ev = pd.read_parquet(INTERIM / "events.parquet"); car = pd.read_parquet(INTERIM / "car.parquet")
_P = np.load(INTERIM / "paths.npz"); P = {k: _P[k] for k in _P.files}; car["row"] = np.arange(len(car))   # load once (npz re-reads on every access)
d = car.merge(ev, on=["symbol", "call_dt"], how="left")
fbp = INTERIM / "finbert_scores.parquet"
if fbp.exists(): d = d.merge(pd.read_parquet(fbp), on=["symbol", "call_dt"], how="left")
suep = INTERIM / "sue.parquet"
if suep.exists(): d = d.merge(pd.read_parquet(suep)[["symbol", "call_dt", "sue"]], on=["symbol", "call_dt"], how="left")
d["t_sig"] = pd.to_datetime(d.t_sig); d["year"] = d.t_sig.dt.year; d["ym"] = d.t_sig.dt.to_period("M")
d = d[(d.year >= 2006) & (d.year <= 2025)].sort_values("t_sig").reset_index(drop=True)
d["ldv"] = np.log(d.dollar_vol.clip(lower=1))
CTRL = ["ldv", "idio_sd", "beta_mkt"]; EAR = ["ar0"] + (["sue"] if "sue" in d else [])
LM = ["full_tone", "prep_tone", "qa_tone", "full_neg", "qa_neg", "full_unc", "qa_unc"]
FB = [c for c in ["fb_s_prep", "fb_s_qa", "fb_all_s"] if c in d]
def trailing_rank(dates, vals, win_days=RANK_WIN_DAYS, min_n=RANK_MIN):
    """rank of each value among events of the previous `win_days` calendar days (strictly earlier signal days), in [-0.5, 0.5].
    Only information available on the signal day is used (no look-ahead); too little history or missing value -> 0."""
    dt = dates.values.astype("datetime64[D]"); v = vals.values.astype(float); out = np.zeros(len(v))
    lo = np.searchsorted(dt, dt - np.timedelta64(win_days, "D"), side="left"); hi = np.searchsorted(dt, dt, side="left")
    for i in range(len(v)):
        if np.isnan(v[i]) or hi[i] - lo[i] < min_n: continue
        past = v[lo[i]:hi[i]]; past = past[~np.isnan(past)]
        if len(past) < min_n: continue
        out[i] = (np.sum(past < v[i]) + 0.5 * np.sum(past == v[i]) + 0.5) / (len(past) + 1) - 0.5
    return out
for c in CTRL + EAR + LM + FB:        # rank against the previous two years of events -> [-0.5, 0.5], missing / no history -> 0
    d[c + "_r"] = trailing_rank(d.t_sig, d[c], min_n=RANK_MIN if c not in FB else 40)
R = lambda cols: [c + "_r" for c in cols]
LO, HI = np.nanpercentile(d.loc[d.year <= TRAIN_END_YEAR, "car_drift"], [1, 99])      # winsorising limits for evaluation: pre-test data only
LO0, HI0 = np.nanpercentile(d.loc[d.year <= TRAIN_END_YEAR, "ar0"], [1, 99])
KPOS = int(round(0.10 * (d.year <= TRAIN_END_YEAR).sum() / (TRAIN_END_YEAR - 2006 + 1) * DRIFT_H / 252))   # expected open positions per leg, from pre-test event rate
KEY["position_size_1_over"] = KPOS
KEY["n_events"] = int(len(d)); KEY["n_firms"] = int(d.symbol.nunique())
KEY["period"] = [str(d.t_sig.min().date()), str(d.t_sig.max().date())]
KEY["finbert_events"] = int(d[FB[0]].notna().sum()) if FB else 0
d.to_parquet(PROC / "analysis_sample.parquet")

# ------------------------------------------------------------------ OOS machinery
def fit_predict(kind, Xtr, ytr, Xte, dates_tr):
    if kind == "ols": m = LinearRegression().fit(Xtr, ytr); return m.predict(Xte), m.predict(Xtr)
    # tuned models: validate on the last 12 months of training, 95-day embargo before it
    vs = dates_tr.max() - pd.Timedelta(days=365); inner = (dates_tr < vs - pd.Timedelta(days=95)).values; val = (dates_tr >= vs).values
    grid = ([dict(alpha=a, l1_ratio=l) for a in (1e-4, 1e-3, 1e-2) for l in (0.2, 0.8)] if kind == "enet"
            else [dict(num_leaves=nl, n_estimators=n, min_child_samples=mc) for nl in (4, 8) for n in (100, 300) for mc in (200, 800)])
    mk = (lambda p: ElasticNet(**p, max_iter=5000)) if kind == "enet" else \
         (lambda p: lgb.LGBMRegressor(**p, learning_rate=0.03, subsample=0.7, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10, verbose=-1, n_jobs=2, random_state=SEED))
    best = max(grid, key=lambda p: -np.mean((mk(p).fit(Xtr[inner], ytr[inner]).predict(Xtr[val]) - ytr[val]) ** 2))
    m = mk(best).fit(Xtr, ytr); return m.predict(Xte), m.predict(Xtr)

def run_oos(df, feats, kind, years, target="car_drift", embargo=95, min_train=3000):
    pred = pd.Series(np.nan, index=df.index); X = df[feats].values; y = df[target].values
    for Y in years:
        tr = (df.t_sig < pd.Timestamp(Y, 1, 1) - pd.Timedelta(days=embargo)).values; te = (df.year == Y).values
        if tr.sum() < min_train or te.sum() == 0: continue
        lo, hi = np.nanpercentile(y[tr], [1, 99]); ytr = np.clip(y[tr], lo, hi)
        pred[te] = fit_predict(kind, X[tr], ytr, X[te], df.t_sig[tr])[0]
    return pred

def ic_by(df, pred, target="car_drift", by="ym", minn=30):
    m = pred.notna(); s = df[m]; p = pred[m]
    return pd.Series({k: spearmanr(p[g.index], g[target])[0] for k, g in s.groupby(by) if len(g) >= minn}).dropna()

def metrics(df, pred, target="car_drift", by="ym", minn=30):
    m = pred.notna(); s = df[m]; p = pred[m]
    y = s[target].clip(LO, HI)        # winsorised target for R2 (limits from pre-test data)
    r2 = 1 - ((y - p) ** 2).sum() / (y ** 2).sum()
    ic = pd.Series({k: spearmanr(p[g.index], g[target])[0] for k, g in s.groupby(by) if len(g) >= minn}).dropna()
    ols = sm.OLS(ic.values, np.ones(len(ic))).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return dict(n=int(m.sum()), r2_oos=float(r2), ic=float(ic.mean()), ic_t=float(ols.tvalues[0]))

# ------------------------------------------------------------------ portfolios (event time, overlapping 60-day holds)
cal = pd.DatetimeIndex(P["cal"]); ND = len(cal); H = DRIFT_H
ffd = pd.read_parquet(INTERIM / "ff_daily.parquet")

def leg_series(idx, key="ret", k=None):
    """daily excess return of one leg plus one-way turnover per day. Every position has the SAME pre-specified size 1/KPOS of
    capital (KPOS from the pre-test event rate), is opened at the close of t_sig+LAG, held DRIFT_H days and never re-weighted."""
    Rr = np.zeros(ND); N = np.zeros(ND); ent = np.zeros(ND); ext = np.zeros(ND)
    ROW = d.row.values
    for e in idx:
        i0 = int(P["i0"][ROW[e]]) + LAG; Rr[i0 + 1:i0 + H + 1] += P[key][ROW[e]]; N[i0 + 1:i0 + H + 1] += 1
        ent[i0 + 1] += 1; ext[min(i0 + H + 1, ND - 1)] += 1
    k = k or KPOS; ret = Rr / k; tw = (ent + ext) / k      # exposure varies with the earnings season; turnover only from entries and exits
    return pd.Series(ret, index=cal), pd.Series(tw, index=cal), pd.Series(N, index=cal)

def signals(df, pred, q=0.1, months=3):
    """long if pred >= 90th pct, short if <= 10th pct of predictions made in the previous 3 calendar months (past only)."""
    s = df[pred.notna()].assign(p=pred.dropna()); L, S = [], []
    per = s.ym.astype("int64")
    for m, g in s.groupby("ym"):
        hist = s[(s.ym < m) & (s.ym >= m - months)]
        if len(hist) < 150: continue
        lo, hi = hist.p.quantile(q), hist.p.quantile(1 - q)
        L += list(g.index[g.p >= hi]); S += list(g.index[g.p <= lo])
    return L, S

def perf(r, bps_note=""):
    r = r.dropna(); eq = (1 + r).cumprod()
    return dict(ann_ret=float(r.mean() * 252), ann_vol=float(r.std() * np.sqrt(252)), sharpe=float(r.mean() / r.std() * np.sqrt(252)),
                max_dd=float((eq / eq.cummax() - 1).min()))

def alpha(r):
    X = sm.add_constant(ffd.reindex(r.index)[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]]); ok = X.notna().all(1)
    f = sm.OLS(r[ok], X[ok]).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return float(f.params["const"] * 252), float(f.tvalues["const"])

def run_port(df, pred, c_bps=10.0, mask=None, borrow=0.0, label=""):
    L, S = signals(df, pred)
    if len(L) > 0.4 * pred.notna().sum() or len(S) > 0.4 * pred.notna().sum(): return None   # degenerate (near-constant) predictions: no usable ranking
    if mask is not None: L = [e for e in L if mask[e]]; S = [e for e in S if mask[e]]
    if len(L) < 50 or len(S) < 50: return None
    rl, tl, nl = leg_series(L); rs, ts, ns = leg_series(S)
    ok = (nl > 0) & (ns > 0); first = ok.idxmax(); ok = ok & (ok.index >= first)
    c = c_bps / 1e4
    gross = (rl - rs)[ok]; net = (rl - rs - c * (tl + ts) - borrow / 252 * (ns > 0))[ok]
    longnet = (rl - c * tl)[ok]
    rl2, _, _ = leg_series(L, "ar"); rs2, _, _ = leg_series(S, "ar")      # factor-neutral version: abnormal returns (event betas), same trades and costs
    abn_gross = (rl2 - rs2)[ok]; abn_net = (rl2 - rs2 - c * (tl + ts) - borrow / 252 * (ns > 0))[ok]
    a, ta = alpha(net)
    out = dict(label=label, n_long=len(L), n_short=len(S), gross=perf(gross), net=perf(net), long_only=perf(longnet), abn_gross=perf(abn_gross), abn_net=perf(abn_net),
               alpha_net=a, alpha_t=ta, turnover_ann=float((tl + ts)[ok].sum() / ok.sum() * 252),
               avg_leg_exposure=float(((nl[ok] + ns[ok]) / 2).mean() / KPOS))
    return out, net, gross, longnet, abn_net

def flat(o, prefix=""):
    r = {"label": o["label"], "n_long": o["n_long"], "n_short": o["n_short"]}
    for k in ("gross", "net", "long_only", "abn_gross", "abn_net"):
        for m, v in o[k].items(): r[f"{k}_{m}"] = v
    r.update(alpha_net=o["alpha_net"], alpha_t=o["alpha_t"], turnover_ann=o["turnover_ann"], avg_leg_exposure=o["avg_leg_exposure"]); return r

TEST = list(range(2012, 2026))
# ------------------------------------------------------------------ H1: text vs immediate reaction (in-sample association)
def h1(df, feats, name):
    X = sm.add_constant(df[feats + R(CTRL)]); y = df.ar0.clip(LO0, HI0)
    f = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.symbol)[0]})
    base = sm.OLS(y, sm.add_constant(df[R(CTRL)])).fit()
    t = pd.DataFrame({"coef": f.params, "t": f.tvalues}).loc[feats]; t["model"] = name
    return t, float(f.rsquared - base.rsquared)
t1, dr2 = h1(d, R(LM), "LM, full sample"); KEY["h1_lm_delta_r2"] = dr2; t1.to_csv(RESULTS / "h1_reaction_lm.csv")
if FB:
    sub = d[d[FB[0]].notna()]
    t2, dr2f = h1(sub, R(LM + FB), "LM+FinBERT, FinBERT subsample"); KEY["h1_fb_delta_r2"] = dr2f; t2.to_csv(RESULTS / "h1_reaction_finbert.csv")

# ------------------------------------------------------------------ main ladder (full sample)
ladder = {"L1 EAR+controls (OLS)": (R(EAR + CTRL), "ols"), "L2 +LM tone (OLS)": (R(EAR + CTRL + LM), "ols"),
          "L2b LM only+controls (OLS)": (R(CTRL + LM), "ols"),
          "L4a +LM (elastic net)": (R(EAR + CTRL + LM), "enet"), "L4b +LM (LightGBM)": (R(EAR + CTRL + LM), "lgbm"),
          "L4c no text (LightGBM)": (R(EAR + CTRL), "lgbm"), "L4d no text (elastic net)": (R(EAR + CTRL), "enet")}
preds, rows, ports, series = {}, [], [], {}
for name, (f, k) in ladder.items():
    preds[name] = run_oos(d, f, k, TEST); m = metrics(d, preds[name]); m["model"] = name; rows.append(m); print(name, m, flush=True)
pd.DataFrame(rows).to_csv(RESULTS / "oos_metrics_full.csv", index=False)
# paired tests: does adding text raise the monthly rank IC for the SAME model class? (difference of monthly ICs, Newey-West)
pt = []
for a_, b_ in (("L2 +LM tone (OLS)", "L1 EAR+controls (OLS)"), ("L4b +LM (LightGBM)", "L4c no text (LightGBM)"), ("L4a +LM (elastic net)", "L4d no text (elastic net)")):
    dif = (ic_by(d, preds[a_]) - ic_by(d, preds[b_])).dropna(); f_ = sm.OLS(dif.values, np.ones(len(dif))).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    pt.append(dict(with_text=a_, without_text=b_, ic_diff=float(dif.mean()), t=float(f_.tvalues[0]), r2_diff=float(metrics(d, preds[a_])["r2_oos"] - metrics(d, preds[b_])["r2_oos"])))
pd.DataFrame(pt).to_csv(RESULTS / "paired_text_vs_no_text.csv", index=False); print(pd.DataFrame(pt))
for name in ladder:
    o = run_port(d, preds[name], label=name)      # ladder entries with a degenerate (near-constant) prediction are skipped
    if o: ports.append(flat(o[0])); series[name] = o[4]
pd.DataFrame(ports).to_csv(RESULTS / "portfolios_c10bps.csv", index=False)
pd.DataFrame(series).to_parquet(RESULTS / "net_ls_series.parquet")

# naive benchmark: equal-weight all test events, same holding rule (long only, no signal)
allL = list(d.index[d.year >= 2012]); rl, tl, nl = leg_series(allL, k=10 * KPOS); ok = nl > 0      # 10x more positions than a decile leg -> same exposure
KEY["naive_long_all"] = perf((rl - 10 / 1e4 * tl)[ok]); KEY["naive_long_alpha"] = alpha((rl - 10 / 1e4 * tl)[ok])

# ------------------------------------------------------------------ costs sensitivity & robustness for the best linear text model
best = max(rows, key=lambda r: r["ic"])["model"] if rows else None; KEY["best_by_ic"] = best
pb = preds["L2 +LM tone (OLS)"]; p1 = preds["L1 EAR+controls (OLS)"]
sens = []
for nm, pp in (("L1", p1), ("L2", pb), ("L4b", preds["L4b +LM (LightGBM)"]), ("L4c", preds["L4c no text (LightGBM)"])):
    for c in (0, 5, 10, 20, 50):
        o = run_port(d, pp, c_bps=c, label=f"{nm} cost {c}bps")
        if o: sens.append(flat(o[0]) | {"model": nm, "cost_bps": c})
pd.DataFrame(sens).to_csv(RESULTS / "cost_sensitivity.csv", index=False)

rob = []
def add(tag, o, nm):
    if o: rob.append(flat(o[0]) | {"test": tag, "model": nm})
for nm, pp in (("L1", p1), ("L2", pb), ("L4b", preds["L4b +LM (LightGBM)"]), ("L4c", preds["L4c no text (LightGBM)"])):
    for tag, mk in (("2012-2019", d.year <= 2019), ("2020-2021 (COVID)", d.year.isin([2020, 2021])), ("2022-2025", d.year >= 2022),
                    ("excl. 2020", d.year != 2020)):
        add(tag, run_port(d, pp, mask=mk.values, label=tag), nm)
    tert = pd.cut(d.ldv_r, [-1, -1 / 6, 1 / 6, 1], labels=False)      # size terciles from the trailing rank of dollar volume (past information only)
    for t_, tag in ((0, "small third (by dollar volume)"), (1, "mid third"), (2, "large third")):
        add(tag, run_port(d, pp, mask=(tert == t_).values, label=tag), nm)
pd.DataFrame(rob).to_csv(RESULTS / "robustness.csv", index=False)

# subperiod OOS metrics
sp = []
for nm, pp in (("L1", p1), ("L2", pb), ("L4b", preds["L4b +LM (LightGBM)"]), ("L4c", preds["L4c no text (LightGBM)"])):
    for tag, mk in (("2012-2019", d.year <= 2019), ("2020-2021", d.year.isin([2020, 2021])), ("2022-2025", d.year >= 2022)):
        m = metrics(d[mk], pp[mk]); sp.append(m | {"model": nm, "period": tag})
pd.DataFrame(sp).to_csv(RESULTS / "oos_metrics_subperiods.csv", index=False)

# placebo: shuffle the text vector across events inside each calendar month (breaks text-return link, keeps cross-sectional distribution)
pl = []
for k in range(int(__import__('os').environ.get('N_PLACEBO', 20))):
    dd = d.copy(); sh = dd.groupby("ym")[R(LM)].transform(lambda s: rng.permutation(s.values))
    dd[R(LM)] = sh
    pp = run_oos(dd, R(EAR + CTRL + LM), "ols", TEST); m = metrics(dd, pp); pl.append(m["r2_oos"] - metrics(d, p1)["r2_oos"])
KEY["placebo_incr_r2_mean"] = float(np.mean(pl)); KEY["placebo_incr_r2_p95"] = float(np.percentile(pl, 95)); KEY["placebo_incr_r2_all"] = [float(x) for x in pl]
KEY["real_incr_r2_L2_vs_L1"] = float(metrics(d, pb)["r2_oos"] - metrics(d, p1)["r2_oos"])

# average 60-day CAR by predicted quintile (descriptive; ranks use all test events)
q = []
for nm, pp in (("L1", p1), ("L2", pb), ("L4b LightGBM", preds["L4b +LM (LightGBM)"])):
    s = d[pp.notna()].assign(p=pp.dropna()); s["q"] = np.nan      # quintile cut-offs from the previous 3 months of predictions (past only)
    for m_, g_ in s.groupby("ym"):
        hist = s[(s.ym < m_) & (s.ym >= m_ - 3)].p
        if len(hist) < 150: continue
        s.loc[g_.index, "q"] = 1 + np.searchsorted(hist.quantile([.2, .4, .6, .8]).values, g_.p.values)
    t = s.dropna(subset=["q"]).groupby("q").car_drift.agg(["mean", "count"]); t["model"] = nm; q.append(t.reset_index())
pd.concat(q).to_csv(RESULTS / "quintiles.csv", index=False)

# ------------------------------------------------------------------ FinBERT subsample (same events for every model)
if FB:
    sub = d[d[FB[0]].notna()].reset_index(drop=True); sub["yq"] = sub.t_sig.dt.to_period("Q"); fr = []
    for nm, f in (("L1 EAR+controls", R(EAR + CTRL)), ("L2 +LM", R(EAR + CTRL + LM)), ("L3 +FinBERT", R(EAR + CTRL + FB)),
                  ("L2+L3 LM and FinBERT", R(EAR + CTRL + LM + FB))):
        pp = run_oos(sub, f, "ols", list(range(2014, 2026)), min_train=500); m = metrics(sub, pp, by="yq", minn=20); m["model"] = nm; fr.append(m)
    pd.DataFrame(fr).to_csv(RESULTS / "oos_metrics_finbert_subsample.csv", index=False); print(pd.DataFrame(fr))
    KEY["corr_lm_fb"] = float(sub[["qa_tone", "fb_s_qa"]].corr(method="spearman").iloc[0, 1]) if "fb_s_qa" in sub else None


# ------------------------------------------------------------------ error analysis
pd.DataFrame(preds).to_parquet(RESULTS / "oos_predictions.parquet")
ea = []
tm = d[pb.notna()]; y = tm.car_drift; y2 = y ** 2
top = y.abs() >= y.abs().quantile(0.99)
KEY["share_ss_top1pct_events"] = float(y2[top].sum() / y2.sum()); KEY["car_sd"] = float(y.std()); KEY["car_median_abs"] = float(y.abs().median())
tert = pd.cut(d.ldv_r, [-1, -1 / 6, 1 / 6, 1], labels=False)
hour = d.call_dt.dt.hour + d.call_dt.dt.minute / 60
groups = {"small third": tert == 0, "mid third": tert == 1, "large third": tert == 2,
          "call before 9:30 (pre-open)": hour < 9.5, "call 9:30-16:00 (intraday)": (hour >= 9.5) & (hour < 16), "call after 16:00": hour >= 16,
          "announcement return in top/bottom decile": d.ar0.abs() >= d.loc[d.year <= TRAIN_END_YEAR, "ar0"].abs().quantile(0.9)}
for nm, pp in (("L1", p1), ("L2", pb), ("L4b", preds["L4b +LM (LightGBM)"]), ("L4c", preds["L4c no text (LightGBM)"])):
    for g, mk in groups.items():
        m = metrics(d[mk], pp[mk]); ea.append(m | {"model": nm, "group": g})
pd.DataFrame(ea).to_csv(RESULTS / "error_analysis_ic.csv", index=False)

json.dump(KEY, open(RESULTS / "key_numbers.json", "w"), indent=2, default=str)
print(json.dumps(KEY, indent=2, default=str)[:1500])
