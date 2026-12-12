"""Step 8: Statistical validation (permutation, random assignment, stable cohort, FDR)."""
import json
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.validation.null_models import (
    temporal_permutation_test,
    random_assignment_null,
    stable_cohort_analysis,
    apply_fdr_correction,
)
from dialects.validation.statistical import bootstrap_ci, compute_effect_sizes

BASE = Path(__file__).resolve().parents[1]

with open(BASE / "configs" / "validation.yaml") as f:
    cfg = yaml.safe_load(f)
with open(BASE / "configs" / "convergence.yaml") as f:
    conv_cfg = yaml.safe_load(f)

EMB_DIR = BASE / "data" / "embeddings"
SELECTED = BASE / "data" / "analysis" / "selected_submolts.json"
ANALYSIS_DIR = BASE / "data" / "analysis"
RESULTS_DIR = BASE / "results" / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=== Step 8: Validation ===")

# Load computed trends
trends = pd.read_parquet(ANALYSIS_DIR / "convergence_slopes.parquet")

# FDR correction
print("\nFDR correction...")
trends_fdr = apply_fdr_correction(trends, alpha=cfg["fdr_alpha"])
trends_fdr.to_csv(RESULTS_DIR / "convergence_slopes_fdr.csv", index=False)
n_sig = trends_fdr["significant_fdr"].sum()
print(f"  {n_sig}/{len(trends_fdr)} significant after FDR correction")

# Temporal permutation
print("\nTemporal permutation test...")
perm_results = temporal_permutation_test(
    EMB_DIR, SELECTED,
    n_permutations=cfg["permutation_test"]["n_permutations"],
    sample_size=conv_cfg["convergence"]["sample_size_per_window"],
    seed=cfg["permutation_test"]["seed"],
)
perm_results.to_csv(RESULTS_DIR / "permutation_test.csv", index=False)
print(perm_results[["submolt", "observed_slope", "null_mean", "p_value"]].to_string())

# Random assignment null
print("\nRandom assignment null model...")
rand_results = random_assignment_null(
    EMB_DIR, SELECTED,
    n_iterations=cfg["random_assignment"]["n_iterations"],
    sample_size=conv_cfg["convergence"]["sample_size_per_window"],
    seed=cfg["random_assignment"]["seed"],
)
with open(ANALYSIS_DIR / "random_assignment_null.json", "w") as f:
    json.dump({k: v for k, v in rand_results.items() if k != "null_mean_slopes"}, f, indent=2)
np.save(ANALYSIS_DIR / "random_assignment_null_slopes.npy", rand_results["null_mean_slopes"])

# Stable cohort
print("\nStable cohort analysis...")
stable = stable_cohort_analysis(
    EMB_DIR, SELECTED,
    min_weeks_present=cfg["stable_cohort_min_weeks"],
    seed=cfg["permutation_test"]["seed"],
)
stable.to_csv(RESULTS_DIR / "stable_cohort.csv", index=False)
print(stable.to_string())

# Bootstrap CIs on mean slope
print("\nBootstrap CIs...")
slopes = trends["slope"].values
boot = bootstrap_ci(
    slopes,
    n_bootstrap=cfg["bootstrap"]["n_bootstrap"],
    ci=cfg["bootstrap"]["ci"],
    seed=cfg["permutation_test"]["seed"],
)
print(f"  Mean slope: {boot['estimate']:.6f} [{boot['ci_lower']:.6f}, {boot['ci_upper']:.6f}]")

# Effect sizes
with open(ANALYSIS_DIR / "local_vs_global.json") as f:
    comparison = json.load(f)

effects = compute_effect_sizes(slopes, comparison["beta_global"])
print(f"  Cohen's d: {effects['cohens_d']:.3f}")

# Save summary
summary = {**boot, **effects}
with open(RESULTS_DIR / "validation_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nDone.")
