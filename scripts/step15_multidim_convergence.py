"""Step 15: Compute within-submolt convergence across multiple linguistic dimensions
and produce a comparison figure."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import spearmanr

from dialects.convergence.semantic import fit_convergence_trends
from dialects.convergence.multidim import (
    compute_stylistic_convergence,
    compute_lexical_convergence_from_posts,
    combine_dimensions,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main():
    with open(DATA / "analysis" / "selected_submolts.json") as f:
        submolts = json.load(f)

    # --- 1. Semantic (already computed) ---
    print("Loading existing semantic convergence slopes...")
    semantic_slopes = pd.read_parquet(DATA / "analysis" / "convergence_slopes.parquet")

    # --- 2. Stylistic convergence ---
    print("Computing stylistic convergence...")
    stylistic_conv = compute_stylistic_convergence(
        stylistic_dir=DATA / "features" / "stylistic",
        selected_submolts_path=DATA / "analysis" / "selected_submolts.json",
    )
    stylistic_conv.to_parquet(
        DATA / "analysis" / "stylistic_convergence_trends.parquet", index=False,
    )

    # --- 3. Lexical convergence (within-submolt) ---
    print("Computing within-submolt lexical convergence...")
    posts = pd.read_parquet(DATA / "clean" / "posts.parquet")
    posts["created_at"] = pd.to_datetime(posts["created_at"], utc=True)

    # Load vocabulary from word distributions
    word_dist_dir = DATA / "features" / "word_distributions"
    for submolt in submolts:
        p = word_dist_dir / f"{submolt}_weekly.npz"
        if p.exists():
            vocabulary = list(np.load(p, allow_pickle=True)["vocabulary"])
            break

    lexical_conv = compute_lexical_convergence_from_posts(
        posts_df=posts,
        selected_submolts_path=DATA / "analysis" / "selected_submolts.json",
        vocabulary=vocabulary,
    )
    lexical_conv.to_parquet(
        DATA / "analysis" / "lexical_convergence_trends.parquet", index=False,
    )

    # --- 4. Fit trends and combine ---
    print("Fitting trends across dimensions...")
    all_slopes = combine_dimensions(semantic_slopes, stylistic_conv, lexical_conv)
    all_slopes.to_parquet(DATA / "analysis" / "multidim_slopes.parquet", index=False)

    # --- 5. Summary statistics ---
    print("\n=== Multi-Dimensional Convergence Summary ===")
    for dim in ["semantic", "stylistic", "lexical"]:
        dim_slopes = all_slopes[all_slopes["dimension"] == dim]
        n_pos = (dim_slopes["slope"] > 0).sum()
        n_sig = (
            (dim_slopes["slope"] > 0) & (dim_slopes["slope_pvalue"] < 0.05)
        ).sum()
        mean_slope = dim_slopes["slope"].mean()
        print(f"  {dim:12s}: {n_pos}/{len(dim_slopes)} positive, "
              f"{n_sig} significant, mean slope = {mean_slope:.5f}")

    # --- 6. Cross-dimension concordance ---
    pivot = all_slopes.pivot(index="submolt", columns="dimension", values="slope")
    if "semantic" in pivot.columns and "stylistic" in pivot.columns:
        rho, p = spearmanr(
            pivot["semantic"].dropna(),
            pivot["stylistic"].reindex(pivot["semantic"].dropna().index).dropna(),
        )
        print(f"\n  Spearman(semantic, stylistic) = {rho:.3f}, p = {p:.4f}")
    if "semantic" in pivot.columns and "lexical" in pivot.columns:
        common = pivot[["semantic", "lexical"]].dropna()
        if len(common) > 3:
            rho, p = spearmanr(common["semantic"], common["lexical"])
            print(f"  Spearman(semantic, lexical)   = {rho:.3f}, p = {p:.4f}")

    # --- 7. Figure ---
    print("\nGenerating multi-dimensional convergence figure...")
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
        ax.set_xlabel("Convergence slope (β)")
        ax.set_title(f"{dim.capitalize()} dimension")

    axes[0].set_ylabel("Submolt")
    fig.suptitle(
        "Within-submolt convergence across linguistic dimensions",
        fontsize=13, y=1.02,
    )
    plt.tight_layout()
    fig.savefig(
        ROOT / "results" / "figures" / "fig_multidim_convergence.pdf",
        bbox_inches="tight", dpi=300,
    )
    plt.close()
    print("Figure saved to results/figures/fig_multidim_convergence.pdf")


if __name__ == "__main__":
    main()
