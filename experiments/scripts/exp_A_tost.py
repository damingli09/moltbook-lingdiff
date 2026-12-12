"""Experiment A: Equivalence testing (TOST) for the adaptation coefficient.

Reviewer point: beta_1 = -0.002 with p < 1e-100 is a *detected* effect, not
"no effect". The claim "no meaningful adaptation" needs an equivalence test:
pre-specify the smallest effect that would count as meaningful adaptation,
then test whether the estimate (CI and all) falls inside [-delta, +delta].

We run TOST at several candidate bounds and justify each bound against
quantities already in the paper:
  - the mean community-level convergence slope (0.004/week): adaptation would
    need to be at least this large to account for community convergence;
  - the between-agent SD in alignment (sqrt(agent RE variance)): a per-week
    drift that would traverse 1 between-agent SD over the 18-week window;
  - a fraction of the total similarity scale.

Outputs: experiments/results/A_tost/tost_results.json / .csv
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from exp_utils import ANALYSIS_DIR, RESULTS

OUT = RESULTS / "A_tost"


def tost_from_estimate(est: float, se: float, low: float, high: float, df: float | None = None):
    """TOST using normal (or t) reference. Returns p-value of the equivalence test
    (max of the two one-sided p-values)."""
    if df is None:
        p_lower = 1 - stats.norm.cdf((est - low) / se)   # H0: est <= low
        p_upper = 1 - stats.norm.cdf((high - est) / se)  # H0: est >= high
    else:
        p_lower = 1 - stats.t.cdf((est - low) / se, df)
        p_upper = 1 - stats.t.cdf((high - est) / se, df)
    return max(p_lower, p_upper), p_lower, p_upper


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    with open(ANALYSIS_DIR / "adaptation_mixed_model.json") as f:
        mm = json.load(f)

    est = mm["weeks_since_joining_coef"]
    se = mm["weeks_since_joining_se"]
    n_obs = mm["n_obs"]
    agent_sd = np.sqrt(mm["agent_re_var"])
    resid_sd = np.sqrt(mm["residual_var"])

    # Community-level convergence: mean positive local slope from the paper's analysis
    slopes = pd.read_parquet(ANALYSIS_DIR / "convergence_slopes.parquet")
    mean_local_slope = float(slopes["slope"].mean())

    n_weeks = 18

    bounds = {
        # Bound 1: community convergence rate. If agents adapted at the rate
        # communities converge, adaptation could fully explain convergence.
        "community_convergence_rate": abs(mean_local_slope),
        # Bound 2: drift that would cover one between-agent SD over the window.
        "one_agent_sd_over_window": agent_sd / n_weeks,
        # Bound 3: reviewer's illustrative bound.
        "reviewer_0.005": 0.005,
        # Bound 4: stricter half of reviewer bound.
        "strict_0.0025": 0.0025,
        # Bound 5: very strict — 0.001/week (0.018 over the window).
        "very_strict_0.001": 0.001,
    }

    rows = []
    for name, delta in bounds.items():
        p_tost, p_lo, p_hi = tost_from_estimate(est, se, -delta, delta)
        # 90% CI is the standard TOST-consistent interval
        ci90 = (est - 1.645 * se, est + 1.645 * se)
        rows.append({
            "bound_name": name,
            "delta": delta,
            "delta_over_window": delta * n_weeks,
            "estimate": est,
            "se": se,
            "ci90_lower": ci90[0],
            "ci90_upper": ci90[1],
            "p_tost": p_tost,
            "p_lower_bound": p_lo,
            "p_upper_bound": p_hi,
            "equivalent_at_0.05": bool(p_tost < 0.05),
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tost_results.csv", index=False)

    summary = {
        "estimate": est,
        "se": se,
        "n_obs": n_obs,
        "agent_re_sd": agent_sd,
        "residual_sd": resid_sd,
        "mean_local_convergence_slope": mean_local_slope,
        "n_weeks_window": n_weeks,
        "bounds": {r["bound_name"]: {
            "delta": r["delta"],
            "p_tost": r["p_tost"],
            "equivalent": r["equivalent_at_0.05"],
        } for r in rows},
    }
    with open(OUT / "tost_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=== Experiment A: TOST equivalence tests ===")
    print(f"Adaptation estimate: {est:.6f} (SE {se:.6f}), N={n_obs:,}")
    print(f"Between-agent SD: {agent_sd:.4f}; mean local convergence slope: "
          f"{mean_local_slope:.4f}/week")
    print()
    print(df[["bound_name", "delta", "p_tost", "equivalent_at_0.05"]].to_string(index=False))


if __name__ == "__main__":
    main()
