"""Step 7: figures for the manuscript (all numbers come from results/)."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from config import *
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

s = pd.read_parquet(RESULTS / "net_ls_series.parquet")
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for c in s.columns:
    if c.startswith(("L1", "L2 ", "L4b")):
        r = s[c].dropna(); ax.plot(r.index, (1 + r).cumprod(), label=c, lw=1.2)
ax.set_title("Long-short portfolio of abnormal returns, net of 10 bps costs (growth of 1)"); ax.legend(frameon=False, fontsize=7); ax.set_yscale("log")
fig.tight_layout(); fig.savefig(FIGS / "fig1_cumulative_net.png", dpi=200); plt.close(fig)

q = pd.read_csv(RESULTS / "quintiles.csv")
fig, ax = plt.subplots(figsize=(6.4, 3.0)); w = 0.27
for i, (m, g) in enumerate(q.groupby("model")):
    ax.bar(g.q + (i - 1) * w, g["mean"] * 100, w, label=m)
ax.axhline(0, color="k", lw=.5); ax.set_xlabel("Quintile of predicted 60-day abnormal return (1 = lowest)"); ax.set_ylabel("Mean realised drift CAR, %")
ax.legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(FIGS / "fig2_quintiles.png", dpi=200); plt.close(fig)

r = pd.read_csv(RESULTS / "robustness.csv")
fig, ax = plt.subplots(figsize=(6.4, 3.2)); tags = list(dict.fromkeys(r.test)); w = 0.27
for i, m in enumerate(("L1", "L2", "L4b")):
    g = r[r.model == m].set_index("test").reindex(tags); ax.bar(np.arange(len(tags)) + (i - 1) * w, g.abn_net_sharpe, w, label=m)
ax.set_xticks(range(len(tags))); ax.set_xticklabels(tags, rotation=30, ha="right", fontsize=7); ax.axhline(0, color="k", lw=.5)
ax.set_ylabel("Net Sharpe of abnormal-return L-S (10 bps)"); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIGS / "fig3_robustness_sharpe.png", dpi=200); plt.close(fig)
print("figures done")
