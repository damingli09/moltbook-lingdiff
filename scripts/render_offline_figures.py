"""Render paper figures that steps 12, 13, and 15 would otherwise recompute
from post embeddings / full post text.

The pipeline steps recompute their inputs from the raw embeddings before
plotting. Those embeddings are large and are distributed separately (see the
top-level README, "External data"). This driver instead reads the small,
already-computed intermediates shipped in the data archive and renders the same
figures, so every in-paper figure can be reproduced offline without the
embedding bundle.

Figures produced (identical to the step versions):
  - fig10a_arrival_similarity   (step 12)
  - fig10b_retention_curves     (step 12)
  - fig11_description_confound  (step 13)
  - fig_multidim_convergence    (step 15)

For the remaining figures use the pipeline steps directly, which already read
only shipped intermediates:
  - fig2/3/4/5/7/8              scripts/step10_figures.py
  - fig9_size_moderation        scripts/step11_moderation.py
  - fig_adaptation_population,
    fig_adaptation_slopes        scripts/step16_direct_adaptation.py --figures-only
  - fig_stable_cohort           scripts/step18_stable_cohort_figure.py
  - fig_overview                experiments/scripts/make_overview_figure.py
  - fig_app_{tost,het,prearrival,hac}  experiments/scripts/make_appendix_figures.py
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.viz.figures import (
    fig10a_arrival_similarity,
    fig10b_retention_curves,
    fig11_description_confound,
)

BASE = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = BASE / "data" / "analysis"
FIG_DIR = BASE / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def render_cohort_figures():
    print("Rendering fig10a / fig10b from cohort intermediates...")
    arrival = pd.read_parquet(ANALYSIS_DIR / "cohort_arrival_similarity.parquet")
    karma = pd.read_parquet(ANALYSIS_DIR / "cohort_karma_selection.parquet")
    fig10a_arrival_similarity(arrival, FIG_DIR / "fig10a_arrival_similarity.pdf")
    fig10b_retention_curves(karma, FIG_DIR / "fig10b_retention_curves.pdf")


def render_description_confound():
    print("Rendering fig11 from description-confound intermediates...")
    confound = pd.read_parquet(ANALYSIS_DIR / "description_confound.parquet")
    with open(ANALYSIS_DIR / "description_confound_results.json") as f:
        results = json.load(f)
    fig11_description_confound(confound, results, FIG_DIR / "fig11_description_confound.pdf")


def render_multidim():
    print("Rendering fig_multidim_convergence from multidim_slopes...")
    all_slopes = pd.read_parquet(ANALYSIS_DIR / "multidim_slopes.parquet")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    dims = ["semantic", "stylistic", "lexical"]
    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    for ax, dim, color in zip(axes, dims, colors):
        dim_slopes = all_slopes[all_slopes["dimension"] == dim].sort_values("slope")
        sig_mask = dim_slopes["slope_pvalue"] < 0.05
        ax.barh(
            range(len(dim_slopes)),
            dim_slopes["slope"],
            color=[color if s else "#cccccc" for s in sig_mask],
            edgecolor="none",
            height=0.7,
        )
        ax.set_yticks(range(len(dim_slopes)))
        ax.set_yticklabels(dim_slopes["submolt"], fontsize=6)
        ax.axvline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_xlabel("Convergence slope (beta)")
        ax.set_title(f"{dim.capitalize()} dimension")
    axes[0].set_ylabel("Submolt")
    fig.suptitle(
        "Within-submolt convergence across linguistic dimensions",
        fontsize=13, y=1.02,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_multidim_convergence.pdf", bbox_inches="tight", dpi=300)
    plt.close()


def main():
    print("=== Rendering offline figures from shipped intermediates ===")
    render_cohort_figures()
    render_description_confound()
    render_multidim()
    print(f"\nDone. Figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
