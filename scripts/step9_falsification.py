"""Step 9: Falsification tests (F1-F5)."""
import json
import yaml
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.data.loaders import load_posts
from dialects.validation.falsification import (
    f1_temporal_reversal,
    f2_cross_submolt_mobility,
    f3_karma_placebo,
    f4_topic_controlled_convergence,
    f5_global_detrending,
)

BASE = Path(__file__).resolve().parents[1]

with open(BASE / "configs" / "validation.yaml") as f:
    cfg = yaml.safe_load(f)
with open(BASE / "configs" / "convergence.yaml") as f:
    conv_cfg = yaml.safe_load(f)

EMB_DIR = BASE / "data" / "embeddings"
SELECTED = BASE / "data" / "analysis" / "selected_submolts.json"
ANALYSIS_DIR = BASE / "data" / "analysis"
RESULTS_DIR = BASE / "results" / "tables"

print("=== Step 9: Falsification Tests ===")

convergence = pd.read_parquet(ANALYSIS_DIR / "convergence_trends.parquet")

# F1: Temporal reversal
print("\nF1: Temporal reversal...")
f1 = f1_temporal_reversal(convergence)
f1.to_csv(RESULTS_DIR / "f1_temporal_reversal.csv", index=False)
n_reversed_sig = ((f1["reversed_slope"] > 0) & (f1["reversed_pvalue"] < 0.05)).sum()
print(f"  {n_reversed_sig}/{len(f1)} show significant reversed convergence (should be ~0)")

# F2: Cross-submolt agent mobility
print("\nF2: Cross-submolt agent mobility...")
f2 = f2_cross_submolt_mobility(EMB_DIR, SELECTED)
f2.to_csv(RESULTS_DIR / "f2_cross_submolt_mobility.csv", index=False)
if not f2.empty:
    print(f"  {len(f2)} cross-posting agents")
    print(f"  Mean centroid spread: {f2['centroid_spread'].mean():.4f}")

# F3: Karma placebo
print("\nF3: Karma placebo...")
conformity = pd.read_parquet(ANALYSIS_DIR / "post_conformity.parquet")
posts = load_posts(columns=["id", "score", "content_length", "token_count", "created_at", "submolt"])
f3 = f3_karma_placebo(conformity, posts, n_shuffles=100, seed=cfg["permutation_test"]["seed"])
f3.to_csv(RESULTS_DIR / "f3_karma_placebo.csv", index=False)
if not f3.empty:
    print(f"  Shuffled coef mean: {f3['shuffled_conformity_coef'].mean():.4f}")
    n_sig_shuffled = (f3["shuffled_conformity_pvalue"] < 0.05).sum()
    print(f"  {n_sig_shuffled}/{len(f3)} shuffled are significant (should be ~5%)")

# F4: Topic-controlled convergence
print("\nF4: Topic-controlled convergence...")
f4 = f4_topic_controlled_convergence(
    EMB_DIR, SELECTED,
    n_topics=5,
    sample_size=conv_cfg["convergence"]["sample_size_per_window"],
    seed=cfg["permutation_test"]["seed"],
)
f4.to_csv(RESULTS_DIR / "f4_topic_controlled.csv", index=False)
if not f4.empty:
    n_pos = (f4["slope"] > 0).sum()
    n_sig = ((f4["slope"] > 0) & (f4["slope_pvalue"] < 0.05)).sum()
    print(f"  {n_pos}/{len(f4)} topic-submolt pairs with positive slope, {n_sig} significant")

# F5: Global detrending
print("\nF5: Global detrending...")
f5 = f5_global_detrending(
    EMB_DIR, SELECTED,
    sample_size=conv_cfg["convergence"]["sample_size_per_window"],
    seed=cfg["permutation_test"]["seed"],
)
f5.to_csv(RESULTS_DIR / "f5_global_detrending.csv", index=False)
if not f5.empty:
    n_pos = (f5["detrended_slope"] > 0).sum()
    n_sig = ((f5["detrended_slope"] > 0) & (f5["detrended_pvalue"] < 0.05)).sum()
    print(f"  {n_pos}/{len(f5)} submolts with positive detrended slope, {n_sig} significant")

print("\nDone.")
