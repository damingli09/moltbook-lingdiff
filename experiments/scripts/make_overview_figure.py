"""Composite overview figure (new Fig 1) for the restructured manuscript.

(A) Weekly mean pairwise similarity for 4 representative submolts + global baseline
(B) Distribution of 42 per-submolt convergence slopes vs global slope
(C) Mean JSD across all 861 submolt pairs over time

Vector PDF, 300 dpi for any rasterized elements, fonts sized for \textwidth placement.
"""
import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "data" / "analysis"
OUT = ROOT / "results" / "figures" / "fig_overview.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

trends = pd.read_parquet(ANALYSIS / "convergence_trends.parquet")
glob = pd.read_parquet(ANALYSIS / "global_convergence.parquet")
slopes = pd.read_parquet(ANALYSIS / "convergence_slopes.parquet")
jsd = pd.read_parquet(ANALYSIS / "mean_jsd_per_week.parquet")

def week_num(s):
    m = re.search(r"(\d+)$", str(s))
    return int(m.group(1))

for df in (trends, glob, jsd):
    df["week"] = df["year_week"].map(week_num)

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0,
})

fig = plt.figure(figsize=(7.0, 2.35))
gs = fig.add_gridspec(1, 3, width_ratios=[2.0, 1.05, 1.05], wspace=0.34,
                      left=0.055, right=0.99, top=0.87, bottom=0.17)
axA, axB, axC = [fig.add_subplot(gs[0, i]) for i in range(3)]

# ---- Panel A: representative trends + global baseline ----
picks = ["agentinfrastructure", "agenteconomy", "dev", "introductions"]
colors = {"agentinfrastructure": "#1b9e77", "agenteconomy": "#7570b3",
          "dev": "#d95f02", "introductions": "#e7298a"}
sanity = {}
for sm in picks:
    d = trends[trends.submolt == sm].sort_values("week")
    axA.plot(d.week, d.mean_similarity, marker="o", ms=2.0, lw=0.9,
             color=colors[sm], label=sm, alpha=0.9)
    b = np.polyfit(d.week, d.mean_similarity, 1)
    axA.plot(d.week, np.polyval(b, d.week), color=colors[sm], lw=0.7, ls="--", alpha=0.6)
    sanity[sm] = (len(d), round(b[0], 4))
g = glob.sort_values("week")
axA.plot(g.week, g.mean_similarity, color="black", lw=1.4, ls="-", marker="s",
         ms=2.0, label="global baseline")
bg = np.polyfit(g.week, g.mean_similarity, 1)
sanity["global"] = (len(g), round(bg[0], 4))
axA.set_xlabel("ISO week")
axA.set_ylabel("Mean pairwise cosine similarity")
axA.set_title("(A) Within-submolt similarity: representative trends", loc="left")
axA.legend(ncol=1, frameon=False, loc="upper left", handlelength=1.4,
           borderaxespad=0.1, labelspacing=0.25)
axA.spines[["top", "right"]].set_visible(False)

# ---- Panel B: slope distribution ----
s = slopes["slope"].values
axB.hist(s, bins=17, color="#74a9cf", edgecolor="white", lw=0.4)
axB.axvline(0, color="gray", lw=0.7)
gslope = -0.003
axB.axvline(gslope, color="crimson", lw=1.1, ls="--")
axB.text(gslope + 0.0012, axB.get_ylim()[1] * 0.92, "global\nbaseline",
         fontsize=6, color="crimson", ha="left", va="top")
axB.set_xlabel(r"Convergence slope $\beta_s$")
axB.set_ylabel("Submolts")
axB.set_title("(B) Slope distribution (42 submolts)", loc="left")
axB.spines[["top", "right"]].set_visible(False)
sanity["slopes"] = (len(s), round(float(np.mean(s)), 4), int((s > gslope).sum()))

# ---- Panel C: mean JSD over time ----
j = jsd.sort_values("week")
axC.plot(j.week, j.mean_jsd, color="#54278f", marker="o", ms=2.2, lw=1.1)
axC.fill_between(j.week, j.mean_jsd - j.std_jsd, j.mean_jsd + j.std_jsd,
                 color="#54278f", alpha=0.15, lw=0)
axC.set_xlabel("ISO week")
axC.set_ylabel("Mean JSD (861 pairs)")
axC.set_title("(C) Lexical divergence", loc="left")
axC.spines[["top", "right"]].set_visible(False)
sanity["jsd"] = (len(j), round(float(j.mean_jsd.iloc[0]), 3), round(float(j.mean_jsd.iloc[-1]), 3))

fig.savefig(OUT, dpi=300)
print("saved", OUT)
print("SANITY:", sanity)
