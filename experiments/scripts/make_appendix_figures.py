"""Generate appendix figures + LaTeX table rows for the EACL revision (A, C, V1, V4)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
RES = BASE / "experiments" / "results"
OUT = BASE / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
})
BLUE, GRAY, GREEN, ORANGE = "tab:blue", "0.55", "tab:green", "tab:orange"

# ---------------------------------------------------------------- A: TOST ----
tost = json.loads((RES / "A_tost" / "tost_results.json").read_text())
est, se = tost["estimate"], tost["se"]
rows = [  # (label, key)
    ("Community convergence rate", "community_convergence_rate"),
    ("One between-agent SD / window", "one_agent_sd_over_window"),
    ("Illustrative $0.005$", "reviewer_0.005"),
    ("Strict $0.0025$", "strict_0.0025"),
    ("Very strict $0.001$", "very_strict_0.001"),
]
fig, ax = plt.subplots(figsize=(3.3, 2.3))
for i, (label, key) in enumerate(rows):
    b = tost["bounds"][key]
    d, ok = b["delta"], b["equivalent"]
    y = len(rows) - 1 - i
    ax.plot([-d, d], [y, y], "-", lw=5, color=GREEN if ok else ORANGE,
            alpha=0.75, solid_capstyle="butt")
    ax.annotate(f"$\\pm${d:.4f}".rstrip("0"), (d, y), xytext=(4, -2.5),
                textcoords="offset points", fontsize=7.5, color="0.3")
ax.axvline(0, color="0.75", lw=0.8, ls=":")
ax.axvline(est, color="k", lw=1.4)
ax.annotate(f"$\\hat\\beta_1={est:.4f}$", (est, len(rows) - 0.45),
            xytext=(-4, 2), textcoords="offset points", fontsize=8, ha="right")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7.5)
ax.set_xlabel("adaptation slope (per week)")
ax.set_xlim(-0.0075, 0.0075)
ax.set_ylim(-0.5, len(rows) - 0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_app_tost.pdf")
plt.close(fig)

# ------------------------------------------------- C: per-agent slopes -------
pa = pd.read_parquet(RES / "C_random_slopes" / "per_agent_slopes.parquet")
sl = pa["slope"].values
inr = sl[(sl >= -0.1) & (sl <= 0.1)]
frac_out = 1 - len(inr) / len(sl)
fig, ax = plt.subplots(figsize=(3.3, 2.3))
ax.hist(inr, bins=60, color=BLUE, alpha=0.85, edgecolor="none")
ax.axvline(0, color="0.4", lw=0.9, ls="--")
ax.axvline(np.mean(sl), color=ORANGE, lw=1.4)
ax.annotate(f"mean $= {np.mean(sl):.4f}$", (np.mean(sl), ax.get_ylim()[1] * 0.95),
            xytext=(-6, 0), textcoords="offset points", fontsize=8,
            ha="right", va="top", color=ORANGE)
sig_neg = ((pa.slope < 0) & (pa.pvalue < 0.05)).mean()
sig_pos = ((pa.slope > 0) & (pa.pvalue < 0.05)).mean()
ax.annotate(f"sig. $<0$: {100*sig_neg:.1f}%", (0.02, 0.80), xycoords="axes fraction", fontsize=8)
ax.annotate(f"sig. $>0$: {100*sig_pos:.1f}%", (0.70, 0.80), xycoords="axes fraction", fontsize=8)
ax.set_xlabel("per-agent adaptation slope (per week)")
ax.set_ylabel("agents")
ax.set_xlim(-0.1, 0.1)
fig.tight_layout()
fig.savefig(OUT / "fig_app_het.pdf")
plt.close(fig)
print("C sanity:", len(pa), np.mean(sl).round(5), np.median(sl).round(5),
      round(100 * sig_pos, 1), round(100 * sig_neg, 1))

# ------------------------------------------------------ V1: pre-arrival ------
ar = pd.read_parquet(RES / "V1_context_conditioning" / "multi_submolt_arrivals.parquet")
shift = ar["sim_first_dest"] - ar["sim_prior_dest"]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.4, 4.8))
bins = np.linspace(0, 1, 55)
ax1.hist(ar["sim_prior_dest"], bins=bins, color=BLUE, alpha=0.65,
         label="destination submolt", edgecolor="none")
ax1.hist(ar["sim_prior_alt"], bins=bins, color=GRAY, alpha=0.55,
         label="random alternative", edgecolor="none")
ax1.axvline(ar["sim_prior_dest"].mean(), color=BLUE, lw=1.3)
ax1.axvline(ar["sim_prior_alt"].mean(), color="0.35", lw=1.3, ls="--")
ax1.set_xlabel("similarity of pre-arrival language to centroid")
ax1.set_ylabel("arrival events")
ax1.legend(frameon=False, loc="upper left")
ax1.set_title("(A) Pre-arrival language predicts destination", fontsize=9)
sh = shift[(shift >= -0.6) & (shift <= 0.6)]
ax2.hist(sh, bins=55, color=BLUE, alpha=0.85, edgecolor="none")
ax2.axvline(0, color="0.4", lw=0.9, ls="--")
ax2.axvline(shift.mean(), color=ORANGE, lw=1.4)
ax2.annotate(f"mean $= {shift.mean():.3f}$", (shift.mean(), ax2.get_ylim()[1] * 0.95),
             xytext=(-6, 0), textcoords="offset points", fontsize=8, ha="right",
             va="top", color=ORANGE)
ax2.set_xlabel("context shift toward destination")
ax2.set_ylabel("arrival events")
ax2.set_title("(B) No pull toward the destination", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "fig_app_prearrival.pdf")
plt.close(fig)
print("V1 sanity:", len(ar), ar.sim_prior_dest.mean().round(3), ar.sim_prior_alt.mean().round(3),
      shift.mean().round(3), (ar.sim_first_prior > ar.sim_first_dest).mean().round(3))

# ------------------------------------------------------------- V4: HAC -------
v4 = pd.read_csv(RES / "V4_hac_errors" / "trend_inference_comparison.csv")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.4, 4.8))
ax1.hist(v4["resid_lag1_autocorr"], bins=18, color=BLUE, alpha=0.85, edgecolor="none")
ax1.axvline(0, color="0.4", lw=0.9, ls="--")
ax1.axvline(v4["resid_lag1_autocorr"].mean(), color=ORANGE, lw=1.4)
ax1.annotate(f"mean $= {v4['resid_lag1_autocorr'].mean():.2f}$",
             (v4["resid_lag1_autocorr"].mean(), ax1.get_ylim()[1] * 0.95),
             xytext=(6, 0), textcoords="offset points", fontsize=8, va="top", color=ORANGE)
ax1.set_xlabel("lag-1 autocorrelation of OLS residuals")
ax1.set_ylabel("submolts")
ax1.set_title("(A) Serial correlation is common", fontsize=9)
methods = ["HC3", "HAC", "WLS+HAC"]
pos = [int((v4.fdr_p_hc3 & (v4.slope > 0)).sum()),
       int((v4.fdr_p_hac & (v4.slope > 0)).sum()),
       int((v4.fdr_p_wls_hac & (v4.slope_wls > 0)).sum())]
neg = [int((v4.fdr_p_hc3 & (v4.slope < 0)).sum()),
       int((v4.fdr_p_hac & (v4.slope < 0)).sum()),
       int((v4.fdr_p_wls_hac & (v4.slope_wls < 0)).sum())]
x = np.arange(3)
ax2.bar(x - 0.18, pos, width=0.36, color=BLUE, label="significant positive")
ax2.bar(x + 0.18, neg, width=0.36, color=GRAY, label="significant negative")
for xi, v in zip(x - 0.18, pos):
    ax2.annotate(str(v), (xi, v), xytext=(0, 2), textcoords="offset points",
                 ha="center", fontsize=8)
for xi, v in zip(x + 0.18, neg):
    ax2.annotate(str(v), (xi, v), xytext=(0, 2), textcoords="offset points",
                 ha="center", fontsize=8)
ax2.set_xticks(x)
ax2.set_xticklabels(methods)
ax2.set_ylabel("FDR-significant submolts")
ax2.set_ylim(0, 22)
ax2.legend(frameon=False)
ax2.set_title("(B) Convergence counts by inference method", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "fig_app_hac.pdf")
plt.close(fig)
print("V4 sanity: pos", pos, "neg", neg, "| DW<1.5:",
      int((v4.durbin_watson < 1.5).sum()), "| mean rho1:",
      round(v4.resid_lag1_autocorr.mean(), 3))

# --------------------------- V4 per-submolt LaTeX table rows ------------------
def fmt_p(p, sig):
    if p < 0.001:
        k = int(np.floor(-np.log10(p)))
        s = f"$<10^{{-{k}}}$"
    else:
        s = f"{p:.3f}"
    return s + ("\\,\\checkmark" if sig else "")

def fmt_b(b):
    return f"$-${abs(b):.4f}" if b < 0 else f"{b:.4f}"

v4s = v4.sort_values("slope", ascending=False)
lines = []
for _, r in v4s.iterrows():
    name = r.submolt if r.submolt != "agentinfrastructure" else "agentinfra."
    lines.append(
        f"{name:<20}& {fmt_b(r.slope)} & {fmt_p(r.p_hc3, r.fdr_p_hc3)} & "
        f"{fmt_p(r.p_hac, r.fdr_p_hac)} & {fmt_p(r.p_wls_hac, r.fdr_p_wls_hac)} \\\\"
    )
    if r.slope > 0 and v4s.slope.lt(0).any() and r.submolt == v4s[v4s.slope > 0].iloc[-1].submolt:
        lines.append("\\midrule")
(BASE / "results" / "tables" / "tab_hac_rows.tex").write_text("\n".join(lines) + "\n")
print("table rows written:", len(lines))
print("SMOKE OK")
