"""Step 5: Within-submolt semantic convergence analysis."""
import yaml
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.convergence.semantic import (
    compute_within_submolt_convergence,
    fit_convergence_trends,
    compute_agent_centroid_convergence,
)
from dialects.convergence.rates import compute_global_convergence, compare_local_vs_global

BASE = Path(__file__).resolve().parents[1]

with open(BASE / "configs" / "convergence.yaml") as f:
    cfg = yaml.safe_load(f)

EMB_DIR = BASE / "data" / "embeddings"
SELECTED = BASE / "data" / "analysis" / "selected_submolts.json"
ANALYSIS_DIR = BASE / "data" / "analysis"

print("=== Step 5: Within-Submolt Convergence ===")

conv_cfg = cfg["convergence"]

print("\nComputing pairwise convergence...")
convergence = compute_within_submolt_convergence(
    EMB_DIR, SELECTED,
    sample_size=conv_cfg["sample_size_per_window"],
    min_posts=cfg["min_posts_per_window"],
    seed=conv_cfg["seed"],
)
convergence.to_parquet(ANALYSIS_DIR / "convergence_trends.parquet", index=False)
print(f"  {len(convergence)} submolt-week observations")

print("\nFitting trends...")
trends = fit_convergence_trends(convergence)
trends.to_parquet(ANALYSIS_DIR / "convergence_slopes.parquet", index=False)
print(trends[["submolt", "slope", "slope_pvalue", "r_squared"]].to_string())

print("\nComputing agent centroid convergence...")
agent_conv = compute_agent_centroid_convergence(
    EMB_DIR, SELECTED,
    min_agents_per_week=cfg["min_agents_per_window"],
)
agent_conv.to_parquet(ANALYSIS_DIR / "agent_centroid_convergence.parquet", index=False)

print("\nComputing global convergence baseline...")
global_conv = compute_global_convergence(
    EMB_DIR, SELECTED,
    sample_size_per_week=conv_cfg["sample_size_per_window"],
    seed=conv_cfg["seed"],
)
global_conv.to_parquet(ANALYSIS_DIR / "global_convergence.parquet", index=False)

print("\nComparing local vs global...")
comparison = compare_local_vs_global(trends, global_conv)
print(f"  beta_global: {comparison['beta_global']:.6f}")
print(f"  mean_beta_local: {comparison['mean_beta_local']:.6f}")
print(f"  p_one_sided: {comparison['p_value_one_sided']:.4f}")
print(f"  {comparison['n_positive_diff']}/{comparison['n_submolts']} local > global")

import json
with open(ANALYSIS_DIR / "local_vs_global.json", "w") as f:
    json.dump(comparison, f, indent=2)

print("\nDone.")
