"""Step 11: Size-moderation analysis — does submolt size predict convergence?"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.convergence.moderation import (
    size_moderation_analysis,
    compute_specialization_index,
)
from dialects.viz.figures import fig9_size_moderation

BASE = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = BASE / "data" / "analysis"
EMB_DIR = BASE / "data" / "embeddings"
FIG_DIR = BASE / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("=== Step 11: Size-Moderation Analysis ===")

# 1. Load data
print("\nLoading data...")
slopes = pd.read_parquet(ANALYSIS_DIR / "convergence_slopes.parquet")
descriptors = pd.read_parquet(ANALYSIS_DIR / "selected_submolt_descriptors.parquet")

with open(ANALYSIS_DIR / "selected_submolts.json") as f:
    selected = json.load(f)

# 2. Run moderation analysis
print("\nRunning moderation regressions...")
results = size_moderation_analysis(slopes, descriptors)

# 3. Compute specialization index
print("\nComputing specialization index...")
spec_idx = compute_specialization_index(EMB_DIR, selected)
if not spec_idx.empty:
    print("\nSpecialization Index (distance from global centroid):")
    for _, row in spec_idx.iterrows():
        print(f"  {row['submolt']:25s}  {row['specialization_index']:.4f}")

# 4. Save results
output_path = ANALYSIS_DIR / "moderation_results.json"

# Prepare serializable output (exclude merged_data records to keep JSON clean)
save_results = {
    "univariate_models": results["univariate_models"],
    "combined_model": results["combined_model"],
    "specialization_index": spec_idx.to_dict(orient="records") if not spec_idx.empty else [],
}
with open(output_path, "w") as f:
    json.dump(save_results, f, indent=2)
print(f"\nResults saved to {output_path}")

# 5. Summary table
print("\n" + "=" * 70)
print("UNIVARIATE REGRESSIONS: slope ~ predictor")
print("=" * 70)
print(f"{'Predictor':<25s} {'Coef':>10s} {'SE':>10s} {'p-value':>10s} {'R²':>8s}")
print("-" * 70)
for m in results["univariate_models"]:
    sig = "*" if m["pvalue"] < 0.05 else " "
    print(f"{m['predictor']:<25s} {m['coef']:>10.5f} {m['se']:>10.5f} {m['pvalue']:>10.4f} {m['r_squared']:>7.3f} {sig}")

print()
print("=" * 70)
print("COMBINED MODEL: slope ~ log_n_agents + posts_per_agent + comments_per_post + agent_turnover_frac")
print("=" * 70)
comb = results["combined_model"]
print(f"R² = {comb['r_squared']:.3f}  (adj R² = {comb['r_squared_adj']:.3f})")
print(f"F-test p-value = {comb['f_pvalue']:.4f}")
print(f"N = {comb['n']}")
print()
print(f"{'Predictor':<25s} {'Coef':>10s} {'SE':>10s} {'p-value':>10s}")
print("-" * 60)
for pred in comb["predictors"]:
    sig = "*" if comb["pvalues"][pred] < 0.05 else " "
    print(f"{pred:<25s} {comb['coefs'][pred]:>10.5f} {comb['ses'][pred]:>10.5f} {comb['pvalues'][pred]:>10.4f} {sig}")

# 6. Generate figure
print("\nGenerating Fig 9...")
merged_df = pd.DataFrame(results["merged_data"])
fig9_size_moderation(merged_df, results, FIG_DIR / "fig9_size_moderation.pdf")

print("\nDone.")
