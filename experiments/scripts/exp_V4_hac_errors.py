"""Experiment V4: Serial correlation in weekly trend regressions.

Reviewer point: HC3 handles heteroskedasticity, not autocorrelation; weekly
similarity series are serially correlated, inflating significance of the
per-submolt convergence slopes (and downstream FDR counts). Checks:

  V4a. Refit each submolt's convergence trend with Newey-West (HAC) standard
       errors (Bartlett kernel, lag = floor(4*(T/100)^(2/9)) or min 2).
  V4b. Moving-block bootstrap over weeks (block length 4, 2000 resamples) for
       each submolt slope; report bootstrap p-values.
  V4c. WLS weighting each submolt-week by the number of pairs (inverse of
       sampling-variance proxy) with HAC errors.
  V4d. Durbin-Watson / lag-1 autocorrelation diagnostics of OLS residuals.

Then recompute the FDR-corrected significance counts under each correction and
compare with the paper's 12 positive / 8 negative.

Outputs in experiments/results/V4_hac_errors/.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.stattools import durbin_watson

from exp_utils import ANALYSIS_DIR, RESULTS

OUT = RESULTS / "V4_hac_errors"
SEED = 42
N_BOOT = 2000
BLOCK_LEN = 4


def block_bootstrap_pvalue(t, y, rng, n_boot=N_BOOT, block_len=BLOCK_LEN):
    """Moving-block bootstrap of the OLS slope. Two-sided p for H0: slope=0
    via the percentile-of-zero method on centered resamples."""
    T = len(y)
    X = sm.add_constant(t)
    obs_slope = sm.OLS(y, X).fit().params[1]

    n_blocks = int(np.ceil(T / block_len))
    starts_max = T - block_len
    if starts_max < 1:
        return np.nan, obs_slope

    slopes = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, starts_max + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:T]
        # resample residual structure: keep t fixed, resample y blocks
        yb = y[idx]
        slopes[b] = sm.OLS(yb, X).fit().params[1]

    # center the bootstrap distribution on the observed slope, test H0: 0
    centered = slopes - slopes.mean()
    p = float(min(1.0, 2 * min((centered >= obs_slope).mean(),
                               (centered <= obs_slope).mean()) + 1.0 / n_boot))
    return p, obs_slope


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== Experiment V4: autocorrelation-robust trend inference ===")
    rng = np.random.default_rng(SEED)

    conv = pd.read_parquet(ANALYSIS_DIR / "convergence_trends.parquet")
    rows = []
    for submolt, g in conv.groupby("submolt"):
        g = g.sort_values("year_week").reset_index(drop=True)
        if len(g) < 6:
            continue
        t = np.arange(len(g), dtype=float)
        y = g["mean_similarity"].values
        X = sm.add_constant(t)
        T = len(g)

        ols = sm.OLS(y, X)
        fit_hc3 = ols.fit(cov_type="HC3")

        maxlags = max(2, int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0))))
        fit_hac = ols.fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})

        resid = ols.fit().resid
        dw = float(durbin_watson(resid))
        rho1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1]) if T > 3 else np.nan

        p_boot, slope = block_bootstrap_pvalue(t, y, rng)

        # WLS by n_pairs (sampling precision proxy for a mean of n_pairs values)
        w = g["n_pairs"].values.astype(float)
        fit_wls = sm.WLS(y, X, weights=w).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})

        rows.append({
            "submolt": submolt,
            "slope": float(fit_hc3.params[1]),
            "p_hc3": float(fit_hc3.pvalues[1]),
            "p_hac": float(fit_hac.pvalues[1]),
            "p_block_bootstrap": p_boot,
            "slope_wls": float(fit_wls.params[1]),
            "p_wls_hac": float(fit_wls.pvalues[1]),
            "durbin_watson": dw,
            "resid_lag1_autocorr": rho1,
            "n_weeks": T,
            "hac_maxlags": maxlags,
        })

    df = pd.DataFrame(rows)

    # FDR across submolts under each method
    for col in ["p_hc3", "p_hac", "p_block_bootstrap", "p_wls_hac"]:
        ok = df[col].notna()
        rej = np.zeros(len(df), dtype=bool)
        rej[ok.values] = multipletests(df.loc[ok, col].values, alpha=0.05, method="fdr_bh")[0]
        df[f"fdr_{col}"] = rej
    df.to_csv(OUT / "trend_inference_comparison.csv", index=False)

    def counts(pcol, fdrcol, slope_col="slope"):
        return {
            "sig_positive_fdr": int(((df[slope_col] > 0) & df[fdrcol]).sum()),
            "sig_negative_fdr": int(((df[slope_col] < 0) & df[fdrcol]).sum()),
        }

    summary = {
        "n_submolts": len(df),
        "mean_resid_lag1_autocorr": float(df["resid_lag1_autocorr"].mean()),
        "n_submolts_dw_below_1.5": int((df["durbin_watson"] < 1.5).sum()),
        "hc3": counts("p_hc3", "fdr_p_hc3"),
        "hac_newey_west": counts("p_hac", "fdr_p_hac"),
        "block_bootstrap": counts("p_block_bootstrap", "fdr_p_block_bootstrap"),
        "wls_hac": counts("p_wls_hac", "fdr_p_wls_hac", slope_col="slope_wls"),
    }
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nMean lag-1 residual autocorrelation: {summary['mean_resid_lag1_autocorr']:.3f}; "
          f"{summary['n_submolts_dw_below_1.5']} submolts with DW < 1.5")
    for k in ["hc3", "hac_newey_west", "block_bootstrap", "wls_hac"]:
        print(f"{k:>16}: +{summary[k]['sig_positive_fdr']} / -{summary[k]['sig_negative_fdr']} (FDR 0.05)")


if __name__ == "__main__":
    main()
