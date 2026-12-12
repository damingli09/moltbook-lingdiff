"""Step 16: Direct adaptation test — per-agent trajectory analysis.

For each agent, track distance(post, community centroid) over time and fit:
    similarity_to_centroid ~ weeks_since_joining + (1 | agent_id) + submolt_FE

If the slope is ~0, this directly shows no individual adaptation.

Run with --figures-only to regenerate the figures from the saved
artifacts (adaptation_trajectories.parquet, adaptation_per_submolt.parquet,
adaptation_mixed_model.json) without refitting any models.
"""
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from dialects.convergence.adaptation import (
    compute_agent_trajectories,
    fit_adaptation_model_pooled,
    fit_adaptation_model_per_submolt,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main():
    # --- 1. Compute per-post trajectories ---
    print("Computing per-agent trajectories...")
    trajectories = compute_agent_trajectories(
        embeddings_dir=DATA / "embeddings",
        selected_submolts_path=DATA / "analysis" / "selected_submolts.json",
        min_agent_posts=5,
    )
    trajectories.to_parquet(
        DATA / "analysis" / "adaptation_trajectories.parquet", index=False,
    )
    print(f"  {len(trajectories):,} post-level observations from "
          f"{trajectories['agent_id'].nunique():,} agents in "
          f"{trajectories['submolt'].nunique()} submolts")

    # --- 2. Pooled mixed-effects model ---
    print("\nFitting pooled mixed-effects adaptation model...")
    pooled_result, pooled_model = fit_adaptation_model_pooled(trajectories)

    with open(DATA / "analysis" / "adaptation_mixed_model.json", "w") as f:
        json.dump(pooled_result, f, indent=2)

    print(f"\n=== Pooled Adaptation Model ===")
    print(f"  weeks_since_joining coef: {pooled_result['weeks_since_joining_coef']:.6f}")
    print(f"  SE: {pooled_result['weeks_since_joining_se']:.6f}")
    print(f"  p-value: {pooled_result['weeks_since_joining_pvalue']:.4f}")
    print(f"  95% CI: [{pooled_result['weeks_since_joining_ci_lower']:.6f}, "
          f"{pooled_result['weeks_since_joining_ci_upper']:.6f}]")
    print(f"  Agent RE variance: {pooled_result['agent_re_var']:.6f}")
    print(f"  Residual variance: {pooled_result['residual_var']:.6f}")
    print(f"  N obs: {pooled_result['n_obs']:,}, N agents: {pooled_result['n_agents']:,}")

    slope = pooled_result["weeks_since_joining_coef"]
    p = pooled_result["weeks_since_joining_pvalue"]
    if abs(slope) < 0.001 or p > 0.05:
        print("\n  >> INTERPRETATION: No significant adaptation detected.")
        print("     Agents do not move toward their community centroid over time.")
    else:
        print(f"\n  >> INTERPRETATION: Significant slope detected (β={slope:.5f}, p={p:.4f}).")
        print("     Review direction and magnitude for substantive significance.")

    # --- 3. Per-submolt adaptation slopes ---
    print("\nFitting per-submolt adaptation models...")
    per_submolt = fit_adaptation_model_per_submolt(trajectories)
    per_submolt.to_parquet(
        DATA / "analysis" / "adaptation_per_submolt.parquet", index=False,
    )

    n_pos = (per_submolt["adaptation_slope"] > 0).sum()
    n_sig = (
        (per_submolt["adaptation_slope"] > 0)
        & (per_submolt["adaptation_pvalue"] < 0.05)
    ).sum()
    print(f"  {n_pos}/{len(per_submolt)} positive slopes, {n_sig} significant")

    # --- 4. Figures ---
    make_figures(trajectories, per_submolt, slope)


def make_figures(trajectories, per_submolt, slope):
    """Save the two adaptation figures as standalone single-column PDFs.

    The population-level trajectory appears in the main text and the
    per-submolt slopes in the appendix, so they are separate figures
    rather than panels of one wide figure.
    """
    print("\nGenerating adaptation trajectory figures...")
    figdir = ROOT / "results" / "figures"

    # Figure 1: Population-level binned means (main text)
    fig, ax = plt.subplots(figsize=(7, 6))
    binned = trajectories.groupby("weeks_since_joining").agg(
        mean_sim=("similarity_to_centroid", "mean"),
        se_sim=("similarity_to_centroid", "sem"),
        n=("similarity_to_centroid", "count"),
    ).reset_index()
    binned = binned[binned["n"] >= 50]

    ax.fill_between(
        binned["weeks_since_joining"],
        binned["mean_sim"] - 1.96 * binned["se_sim"],
        binned["mean_sim"] + 1.96 * binned["se_sim"],
        alpha=0.3, color="#2196F3",
    )
    ax.plot(binned["weeks_since_joining"], binned["mean_sim"],
            color="#2196F3", linewidth=2)
    ax.set_xlabel("Weeks since joining")
    ax.set_ylabel("Similarity to community centroid")
    ax.set_title("Population-level adaptation trajectory")

    # Add regression line
    if len(binned) > 2:
        z = np.polyfit(binned["weeks_since_joining"], binned["mean_sim"], 1)
        x_line = np.linspace(binned["weeks_since_joining"].min(),
                             binned["weeks_since_joining"].max(), 100)
        ax.plot(x_line, np.polyval(z, x_line), color="red",
                linestyle="--", linewidth=1.5, label=f"β = {slope:.5f}")
        ax.legend()

    plt.tight_layout()
    fig.savefig(figdir / "fig_adaptation_population.pdf",
                bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Figure saved to results/figures/fig_adaptation_population.pdf")

    # Figure 2: Per-submolt adaptation slopes (appendix)
    fig, ax = plt.subplots(figsize=(7, 6))
    per_submolt_sorted = per_submolt.sort_values("adaptation_slope")
    sig_mask = per_submolt_sorted["adaptation_pvalue"] < 0.05
    colors = ["#F44336" if s else "#cccccc" for s in sig_mask]
    ax.barh(range(len(per_submolt_sorted)), per_submolt_sorted["adaptation_slope"],
            color=colors, edgecolor="none", height=0.7)
    ax.set_yticks(range(len(per_submolt_sorted)))
    ax.set_yticklabels(per_submolt_sorted["submolt"], fontsize=6)
    ax.axvline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Adaptation slope (β)")
    ax.set_title("Per-submolt adaptation slopes")

    plt.tight_layout()
    fig.savefig(figdir / "fig_adaptation_slopes.pdf",
                bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Figure saved to results/figures/fig_adaptation_slopes.pdf")


def figures_only():
    """Regenerate figures from saved artifacts without refitting models."""
    trajectories = pd.read_parquet(
        DATA / "analysis" / "adaptation_trajectories.parquet")
    per_submolt = pd.read_parquet(
        DATA / "analysis" / "adaptation_per_submolt.parquet")
    with open(DATA / "analysis" / "adaptation_mixed_model.json") as f:
        slope = json.load(f)["weeks_since_joining_coef"]
    make_figures(trajectories, per_submolt, slope)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures-only", action="store_true",
                        help="regenerate figures from saved artifacts")
    args = parser.parse_args()
    figures_only() if args.figures_only else main()
