"""Experiment C: Hidden heterogeneity — random slopes and per-agent slopes.

Reviewer point: a single beta_1 near zero could hide half the agents adapting
(+) and half anti-adapting (-). Two checks:

  C1. Random-slopes mixed model:
        sim ~ weeks_since_joining + submolt FE + (1 + weeks | agent)
      Report sigma^2_v (variance of agent-specific slopes). If ~0, essentially
      all agents are flat.
  C2. Per-agent OLS slopes for agents with >= 8 observations; histogram +
      dispersion diagnostics (fraction of agents with |slope| above thresholds,
      bimodality via dip-style quantile checks).

Uses the paper's own trajectories file (data/analysis/adaptation_trajectories.parquet).
Outputs in experiments/results/C_random_slopes/.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.regression.mixed_linear_model import MixedLM

from exp_utils import ANALYSIS_DIR, RESULTS

OUT = RESULTS / "C_random_slopes"
MIN_OBS_PER_AGENT_OLS = 8


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== Experiment C: random slopes & per-agent heterogeneity ===")

    traj = pd.read_parquet(ANALYSIS_DIR / "adaptation_trajectories.parquet")
    traj = traj.dropna(subset=["similarity_to_centroid", "weeks_since_joining"])
    traj = traj[traj["weeks_since_joining"] >= 0].copy()
    print(f"{len(traj):,} observations, {traj['agent_id'].nunique():,} agents")

    # --- C1: random slopes ---
    print("\nFitting random-slopes mixed model (this can take a while)...")
    X = traj[["weeks_since_joining"]].copy()
    sm_dummies = pd.get_dummies(traj["submolt"], prefix="sm", drop_first=True, dtype=float)
    X = pd.concat([X, sm_dummies], axis=1)
    X = sm.add_constant(X)

    exog_re = sm.add_constant(traj[["weeks_since_joining"]])
    model = MixedLM(
        traj["similarity_to_centroid"].values,
        X,
        groups=traj["agent_id"].values,
        exog_re=exog_re,
    )
    res = model.fit(reml=True)

    cov_re = res.cov_re
    var_intercept = float(cov_re.iloc[0, 0])
    var_slope = float(cov_re.iloc[1, 1])
    cov_is = float(cov_re.iloc[0, 1])
    slope_sd = np.sqrt(var_slope)
    ci = res.conf_int().loc["weeks_since_joining"]

    c1 = {
        "fixed_slope": float(res.fe_params["weeks_since_joining"]),
        "fixed_slope_se": float(res.bse_fe["weeks_since_joining"]),
        "fixed_slope_ci": [float(ci[0]), float(ci[1])],
        "var_random_intercept": var_intercept,
        "var_random_slope": var_slope,
        "sd_random_slope": float(slope_sd),
        "cov_intercept_slope": cov_is,
        "residual_var": float(res.scale),
        "n_obs": int(res.nobs),
        "converged": bool(res.converged),
        # Population share expected to have |individual slope| > 0.005/week if
        # slopes ~ N(beta_1, sigma_v^2)
        "frac_agents_abs_slope_gt_0.005": float(
            norm.sf((0.005 - float(res.fe_params["weeks_since_joining"])) / slope_sd)
            + norm.cdf((-0.005 - float(res.fe_params["weeks_since_joining"])) / slope_sd)
        ) if slope_sd > 1e-12 else 0.0,
    }
    print(f"  fixed slope: {c1['fixed_slope']:.6f}, random-slope SD: {slope_sd:.6f}")

    # --- C2: per-agent OLS slopes ---
    print("\nFitting per-agent OLS slopes...")
    rows = []
    for (agent, submolt), g in traj.groupby(["agent_id", "submolt"]):
        if len(g) < MIN_OBS_PER_AGENT_OLS or g["weeks_since_joining"].nunique() < 3:
            continue
        Xa = sm.add_constant(g["weeks_since_joining"].values.astype(float))
        m = sm.OLS(g["similarity_to_centroid"].values, Xa).fit()
        rows.append({
            "agent_id": agent,
            "submolt": submolt,
            "slope": m.params[1],
            "pvalue": m.pvalues[1],
            "n_obs": len(g),
        })
    per_agent = pd.DataFrame(rows)
    per_agent.to_parquet(OUT / "per_agent_slopes.parquet", index=False)

    slopes = per_agent["slope"].values
    c2 = {
        "n_agents_fitted": len(per_agent),
        "mean_slope": float(np.mean(slopes)),
        "median_slope": float(np.median(slopes)),
        "sd_slope": float(np.std(slopes)),
        "q05": float(np.quantile(slopes, 0.05)),
        "q25": float(np.quantile(slopes, 0.25)),
        "q75": float(np.quantile(slopes, 0.75)),
        "q95": float(np.quantile(slopes, 0.95)),
        "frac_positive": float((slopes > 0).mean()),
        "frac_sig_positive": float(((slopes > 0) & (per_agent["pvalue"] < 0.05)).mean()),
        "frac_sig_negative": float(((slopes < 0) & (per_agent["pvalue"] < 0.05)).mean()),
        "frac_abs_gt_0.005": float((np.abs(slopes) > 0.005).mean()),
        "frac_abs_gt_0.01": float((np.abs(slopes) > 0.01).mean()),
    }
    print(f"  {len(per_agent):,} agents; slope SD {c2['sd_slope']:.4f}; "
          f"{c2['frac_sig_positive']:.1%} sig+, {c2['frac_sig_negative']:.1%} sig-")

    # Histogram figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(slopes, bins=80, color="#2196F3", edgecolor="none")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axvline(np.mean(slopes), color="red", linewidth=1.2,
               label=f"mean = {np.mean(slopes):.4f}")
    ax.set_xlabel("Per-agent adaptation slope (Δ similarity / week)")
    ax.set_ylabel("Agents")
    ax.set_title(f"Per-agent OLS adaptation slopes (n={len(per_agent):,}, ≥{MIN_OBS_PER_AGENT_OLS} posts)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "per_agent_slope_histogram.pdf")
    fig.savefig(OUT / "per_agent_slope_histogram.png", dpi=200)
    plt.close(fig)

    with open(OUT / "summary.json", "w") as f:
        json.dump({"C1_random_slopes": c1, "C2_per_agent_ols": c2}, f, indent=2)
    print(f"\nSaved results to {OUT}")


if __name__ == "__main__":
    main()
