"""Step 17: Replace key OLS models with mixed-effects models.

1. Karma-conformity: log(1+score) ~ conformity + controls + submolt_FE + (1|agent_id)
2. Post-level convergence: similarity_to_centroid ~ week + (1|agent_id) per submolt
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

from dialects.convergence.mixed_models import (
    run_karma_conformity_mixed,
    run_convergence_mixed_per_submolt,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main():
    # ====================================================================
    # 1. Mixed-effects karma-conformity regression
    # ====================================================================
    print("=" * 60)
    print("1. Mixed-Effects Karma-Conformity Regression")
    print("=" * 60)

    conformity_df = pd.read_parquet(DATA / "analysis" / "post_conformity.parquet")
    posts = pd.read_parquet(DATA / "clean" / "posts.parquet")
    posts["created_at"] = pd.to_datetime(posts["created_at"], utc=True)

    karma_result, karma_model = run_karma_conformity_mixed(conformity_df, posts)

    with open(DATA / "analysis" / "karma_mixed_model.json", "w") as f:
        json.dump(karma_result, f, indent=2)

    # Load OLS result for comparison
    with open(DATA / "analysis" / "karma_conformity_result.json") as f:
        ols_result = json.load(f)

    print(f"\n{'Metric':<30} {'OLS':>12} {'Mixed':>12}")
    print("-" * 56)
    print(f"{'Conformity coef':<30} {ols_result['conformity_coef']:>12.4f} "
          f"{karma_result['conformity_coef']:>12.4f}")
    print(f"{'Conformity SE':<30} {ols_result['conformity_se']:>12.4f} "
          f"{karma_result['conformity_se']:>12.4f}")
    print(f"{'Conformity p-value':<30} {ols_result['conformity_pvalue']:>12.2e} "
          f"{karma_result['conformity_pvalue']:>12.2e}")
    print(f"{'N observations':<30} {ols_result['n_obs']:>12,} "
          f"{karma_result['n_obs']:>12,}")
    print(f"{'Agent RE variance':<30} {'—':>12} "
          f"{karma_result['agent_re_var']:>12.4f}")
    print(f"{'Residual variance':<30} {'—':>12} "
          f"{karma_result['residual_var']:>12.4f}")

    # Save comparison table
    comparison = pd.DataFrame([
        {
            "model": "OLS (HC3)",
            "conformity_coef": ols_result["conformity_coef"],
            "conformity_se": ols_result["conformity_se"],
            "conformity_pvalue": ols_result["conformity_pvalue"],
            "r_squared": ols_result.get("r_squared"),
            "aic": None,
            "bic": None,
        },
        {
            "model": "Mixed (agent RE)",
            "conformity_coef": karma_result["conformity_coef"],
            "conformity_se": karma_result["conformity_se"],
            "conformity_pvalue": karma_result["conformity_pvalue"],
            "r_squared": None,
            "aic": karma_result["aic"],
            "bic": karma_result["bic"],
        },
    ])

    # ====================================================================
    # 2. Post-level convergence with mixed-effects
    # ====================================================================
    print("\n" + "=" * 60)
    print("2. Post-Level Convergence with Mixed-Effects")
    print("=" * 60)

    convergence_mixed = run_convergence_mixed_per_submolt(
        embeddings_dir=DATA / "embeddings",
        selected_submolts_path=DATA / "analysis" / "selected_submolts.json",
    )
    convergence_mixed.to_parquet(
        DATA / "analysis" / "convergence_mixed_model.parquet", index=False,
    )

    # Load OLS slopes for comparison
    ols_slopes = pd.read_parquet(DATA / "analysis" / "convergence_slopes.parquet")

    merged_slopes = ols_slopes[["submolt", "slope", "slope_pvalue"]].merge(
        convergence_mixed[["submolt", "slope_mixed", "slope_pvalue_mixed"]],
        on="submolt",
        how="inner",
    )
    merged_slopes.columns = [
        "submolt", "slope_ols", "p_ols", "slope_mixed", "p_mixed",
    ]

    # Save comparison
    merged_slopes.to_csv(
        ROOT / "results" / "tables" / "mixed_effects_comparison.csv", index=False,
    )

    print(f"\n{'Submolt':<25} {'OLS slope':>10} {'Mixed slope':>12} "
          f"{'OLS p':>10} {'Mixed p':>10}")
    print("-" * 69)
    for _, row in merged_slopes.sort_values("slope_ols", ascending=False).iterrows():
        print(f"{row['submolt']:<25} {row['slope_ols']:>10.5f} "
              f"{row['slope_mixed']:>12.5f} "
              f"{row['p_ols']:>10.4f} {row['p_mixed']:>10.4f}")

    # Summary
    n_ols_sig = ((merged_slopes["slope_ols"] > 0) & (merged_slopes["p_ols"] < 0.05)).sum()
    n_mixed_sig = ((merged_slopes["slope_mixed"] > 0) & (merged_slopes["p_mixed"] < 0.05)).sum()
    print(f"\nSubmolts with significant positive convergence:")
    print(f"  OLS:   {n_ols_sig}")
    print(f"  Mixed: {n_mixed_sig}")

    from scipy.stats import spearmanr
    rho, p = spearmanr(merged_slopes["slope_ols"], merged_slopes["slope_mixed"])
    print(f"\nSpearman correlation between OLS and mixed slopes: ρ = {rho:.3f}, p = {p:.4f}")

    print("\nAll results saved.")
    print(f"  Karma mixed model: data/analysis/karma_mixed_model.json")
    print(f"  Convergence mixed: data/analysis/convergence_mixed_model.parquet")
    print(f"  Comparison table:  results/tables/mixed_effects_comparison.csv")


if __name__ == "__main__":
    main()
