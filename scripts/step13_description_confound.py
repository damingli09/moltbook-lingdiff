"""Step 13: Description-based confound control for selective attraction."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.convergence.description_confound import (
    embed_agent_descriptions,
    description_confound_analysis,
)

BASE = Path(__file__).resolve().parents[1]
EMB_DIR = BASE / "data" / "embeddings"
ANALYSIS_DIR = BASE / "data" / "analysis"
RESULTS_DIR = BASE / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

AGENTS_PATH = BASE / "data" / "clean" / "agents.parquet"
SELECTED = ANALYSIS_DIR / "selected_submolts.json"
ARRIVAL_PATH = ANALYSIS_DIR / "cohort_arrival_similarity.parquet"

with open(BASE / "configs" / "embedding.yaml") as f:
    emb_cfg = yaml.safe_load(f)

print("=== Step 13: Description Confound Control ===")

# Step 13a: Embed agent descriptions
desc_emb_path = EMB_DIR / "agent_description_embeddings.npy"
desc_meta_path = EMB_DIR / "agent_description_meta.parquet"

if desc_emb_path.exists() and desc_meta_path.exists():
    print("\nLoading cached description embeddings...")
    desc_embeddings = np.load(desc_emb_path)
    desc_meta = pd.read_parquet(desc_meta_path)
else:
    print("\nEmbedding agent descriptions...")
    desc_embeddings, desc_meta = embed_agent_descriptions(
        AGENTS_PATH,
        EMB_DIR,
        model_name=emb_cfg["model_name"],
        batch_size=emb_cfg["batch_size"],
        device=emb_cfg["device"],
    )

print(f"  Description embeddings: {desc_embeddings.shape}")
print(f"  Agents with descriptions: {len(desc_meta):,}")

# Step 13b-c: Run confound analysis
print("\nRunning description confound analysis...")
arrival_df = pd.read_parquet(ARRIVAL_PATH)
print(f"  Arrival records: {len(arrival_df):,}")

confound_df, results = description_confound_analysis(
    arrival_df=arrival_df,
    desc_embeddings=desc_embeddings,
    desc_meta=desc_meta,
    embeddings_dir=EMB_DIR,
    selected_submolts_path=SELECTED,
)

confound_df.to_parquet(ANALYSIS_DIR / "description_confound.parquet", index=False)
with open(ANALYSIS_DIR / "description_confound_results.json", "w") as f:
    json.dump(results, f, indent=2)

# Print results
print(f"\n  Matched newcomers with descriptions: {results['n_matched']:,}")
print(f"  Informative descriptions: {results['n_informative']:,}")
print(f"  Generic descriptions: {results['n_generic']:,}")

decomp = results["decomposition"]
print(f"\n--- Analysis 1: Decomposition ---")
print(f"  OLS: arrival_sim ~ description_sim")
print(f"  R² = {decomp['r_squared']:.4f}")
print(f"  Description coef = {decomp['description_coef']:.4f} (p = {decomp['description_pvalue']:.2e})")

partial = results["partial_delta"]
print(f"\n--- Analysis 2: Partial delta ---")
print(f"  Mean arrival_sim:     {partial['mean_arrival_sim']:.4f}")
print(f"  Mean description_sim: {partial['mean_description_sim']:.4f}")
print(f"  Mean delta (post-desc): {partial['mean_delta']:.4f}")
print(f"  t = {partial['t_stat']:.2f}, p = {partial['p_value']:.2e}")

print(f"\n--- Analysis 3: Stratified robustness ---")
for desc_type, s in results["stratified"].items():
    print(f"  {desc_type} (n={s['n']:,}):")
    print(f"    arrival={s['mean_arrival_sim']:.4f}, baseline={s['mean_baseline_sim']:.4f}, "
          f"delta={s['mean_delta']:.4f}, t={s['t_stat']:.1f}, p={s['p_value']:.2e}")

# Generate figure
print("\nGenerating fig11...")
from dialects.viz.figures import fig11_description_confound
fig11_description_confound(confound_df, results, FIG_DIR / "fig11_description_confound.pdf")

print("\nStep 13 complete.")
