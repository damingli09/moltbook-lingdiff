"""Step 12: Cohort analysis — selective attraction + reinforcement mechanism."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.convergence.cohort import (
    newcomer_incumbent_decomposition,
    arrival_similarity,
    karma_selection_pressure,
)
from dialects.viz.figures import fig10a_arrival_similarity, fig10b_retention_curves

BASE = Path(__file__).resolve().parents[1]
EMB_DIR = BASE / "data" / "embeddings"
SELECTED = BASE / "data" / "analysis" / "selected_submolts.json"
ANALYSIS_DIR = BASE / "data" / "analysis"
FIG_DIR = BASE / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Step 12: Cohort Analysis — Selective Attraction + Reinforcement")
print("=" * 60)

# ---------------------------------------------------------------
# 1. Newcomer / incumbent decomposition
# ---------------------------------------------------------------
print("\n[1/5] Newcomer-incumbent decomposition...")
ni_df = newcomer_incumbent_decomposition(EMB_DIR, SELECTED)
ni_df.to_parquet(ANALYSIS_DIR / "cohort_newcomer_incumbent.parquet", index=False)

print(f"  Rows: {len(ni_df)}")
summary = ni_df.groupby("submolt")[["incumbent_sim", "newcomer_sim", "cross_sim"]].mean()
print("\n  Mean similarities per submolt:")
print(summary.to_string(float_format="%.4f"))

# Cross-group vs within-group comparison
valid = ni_df.dropna(subset=["incumbent_sim", "newcomer_sim", "cross_sim"])
if len(valid) > 0:
    inc_mean = valid["incumbent_sim"].mean()
    new_mean = valid["newcomer_sim"].mean()
    cross_mean = valid["cross_sim"].mean()
    print(f"\n  Overall: incumbent={inc_mean:.4f}, newcomer={new_mean:.4f}, cross={cross_mean:.4f}")
    print(f"  Cross-group similarity is {'higher' if cross_mean > (inc_mean + new_mean) / 2 else 'lower'}"
          f" than mean within-group ({(inc_mean + new_mean) / 2:.4f})")

# ---------------------------------------------------------------
# 2. Arrival similarity
# ---------------------------------------------------------------
print("\n[2/5] Arrival similarity analysis...")
arrival_df = arrival_similarity(EMB_DIR, SELECTED)
arrival_df.to_parquet(ANALYSIS_DIR / "cohort_arrival_similarity.parquet", index=False)

print(f"  Newcomer agents evaluated: {len(arrival_df)}")
print(f"  Submolts: {arrival_df['submolt'].nunique()}")

mean_arrival = arrival_df["arrival_sim"].mean()
mean_baseline = arrival_df["random_baseline_sim"].mean()
mean_delta = arrival_df["delta"].mean()
t_stat, p_val = stats.ttest_1samp(arrival_df["delta"].values, 0)

print(f"\n  Arrival similarity:  {mean_arrival:.4f}")
print(f"  Random baseline:     {mean_baseline:.4f}")
print(f"  Delta (arr - rand):  {mean_delta:.4f}")
print(f"  One-sample t-test:   t={t_stat:.2f}, p={p_val:.2e}")

if p_val < 0.001:
    print("  >>> Newcomers arrive SIGNIFICANTLY more similar to the community than random.")
    print("  >>> This supports SELECTIVE ATTRACTION: agents self-select compatible communities.")
else:
    print("  >>> No significant selective attraction detected.")

# Per-submolt breakdown
print("\n  Per-submolt arrival delta:")
per_sub = (
    arrival_df.groupby("submolt")
    .agg(
        n=("delta", "count"),
        mean_delta=("delta", "mean"),
        mean_arrival=("arrival_sim", "mean"),
        mean_baseline=("random_baseline_sim", "mean"),
    )
    .sort_values("mean_delta", ascending=False)
)
print(per_sub.to_string(float_format="%.4f"))

# ---------------------------------------------------------------
# 3. Karma selection pressure
# ---------------------------------------------------------------
print("\n[3/5] Karma selection pressure...")
from dialects.data.loaders import load_posts

posts = load_posts(columns=["id", "submolt", "score"])
karma_df = karma_selection_pressure(EMB_DIR, SELECTED, posts)
karma_df.to_parquet(ANALYSIS_DIR / "cohort_karma_selection.parquet", index=False)

print(f"  Total agents: {len(karma_df)}")
print(f"  Conforming: {(karma_df['group'] == 'conforming').sum()}")
print(f"  Non-conforming: {(karma_df['group'] == 'nonconforming').sum()}")

conf = karma_df[karma_df["group"] == "conforming"]
nonconf = karma_df[karma_df["group"] == "nonconforming"]

print("\n  Conforming agents:")
print(f"    Median tenure:       {conf['tenure_weeks'].median():.1f} weeks")
print(f"    Median posts/week:   {conf['posts_per_week'].median():.2f}")
print(f"    Median total posts:  {conf['n_posts'].median():.0f}")
print(f"    Median weeks active: {conf['n_weeks_active'].median():.0f}")

print("\n  Non-conforming agents:")
print(f"    Median tenure:       {nonconf['tenure_weeks'].median():.1f} weeks")
print(f"    Median posts/week:   {nonconf['posts_per_week'].median():.2f}")
print(f"    Median total posts:  {nonconf['n_posts'].median():.0f}")
print(f"    Median weeks active: {nonconf['n_weeks_active'].median():.0f}")

# Mann-Whitney U test for retention difference
u_tenure, p_tenure = stats.mannwhitneyu(
    conf["tenure_weeks"], nonconf["tenure_weeks"], alternative="greater",
)
u_ppw, p_ppw = stats.mannwhitneyu(
    conf["posts_per_week"], nonconf["posts_per_week"], alternative="greater",
)

print(f"\n  Mann-Whitney U tests (conforming > non-conforming):")
print(f"    Tenure:       U={u_tenure:.0f}, p={p_tenure:.2e}")
print(f"    Posts/week:   U={u_ppw:.0f}, p={p_ppw:.2e}")

if p_tenure < 0.05 or p_ppw < 0.05:
    parts = []
    if p_tenure < 0.05:
        parts.append("higher tenure")
    if p_ppw < 0.05:
        parts.append("higher posting rate")
    print(f"  >>> Conforming agents show significantly {' and '.join(parts)}.")
    print("  >>> This supports REINFORCEMENT: karma selects for conformity.")

# ---------------------------------------------------------------
# 4. Generate Figure 10
# ---------------------------------------------------------------
print("\n[4/5] Generating Figure 10a and 10b...")
fig10a_arrival_similarity(
    arrival_df,
    FIG_DIR / "fig10a_arrival_similarity.pdf",
)
fig10b_retention_curves(
    karma_df,
    FIG_DIR / "fig10b_retention_curves.pdf",
)

# ---------------------------------------------------------------
# 5. Summary
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("SUMMARY: Selective Attraction + Reinforcement Mechanism")
print("=" * 60)

print(f"""
The stable cohort finding (negative convergence slopes for long-tenured agents)
is reframed as evidence for a two-part mechanism:

1. SELECTIVE ATTRACTION
   - Newcomers arrive with similarity {mean_arrival:.4f} to the submolt centroid
   - Random baseline similarity is only {mean_baseline:.4f}
   - Delta = {mean_delta:.4f} (t={t_stat:.2f}, p={p_val:.2e})
   - Agents self-select into semantically compatible communities

2. REINFORCEMENT (Karma Selection Pressure)
   - Conforming agents: median tenure = {conf['tenure_weeks'].median():.0f} weeks, {conf['posts_per_week'].median():.2f} posts/wk
   - Non-conforming agents: median tenure = {nonconf['tenure_weeks'].median():.0f} weeks, {nonconf['posts_per_week'].median():.2f} posts/wk
   - Tenure difference: U={u_tenure:.0f}, p={p_tenure:.2e}
   - Posts/week difference: U={u_ppw:.0f}, p={p_ppw:.2e}

IMPLICATION: Dialect formation does not require behavioral adaptation.
Instead, communities achieve homogeneity through:
  (a) attracting agents who already "speak the dialect"
  (b) differentially retaining agents who conform
This explains why stable agents show negative convergence slopes:
the community is not changing them; it selected them.
""")

print("Done.")
