"""Step 6: Between-submolt lexical divergence (JSD)."""
import yaml
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.convergence.lexical import (
    compute_pairwise_jsd,
    compute_jsd_trends,
    compute_mean_jsd_per_week,
    compute_embedding_divergence,
)

BASE = Path(__file__).resolve().parents[1]

with open(BASE / "configs" / "convergence.yaml") as f:
    cfg = yaml.safe_load(f)

WORD_DIST_DIR = BASE / "data" / "features" / "word_distributions"
EMB_DIR = BASE / "data" / "embeddings"
SELECTED = BASE / "data" / "analysis" / "selected_submolts.json"
ANALYSIS_DIR = BASE / "data" / "analysis"

print("=== Step 6: Between-Submolt Divergence ===")

div_cfg = cfg["divergence"]

print("\nComputing pairwise JSD...")
jsd = compute_pairwise_jsd(
    WORD_DIST_DIR, SELECTED,
    smoothing_alpha=div_cfg["smoothing_alpha"],
)
jsd.to_parquet(ANALYSIS_DIR / "pairwise_jsd.parquet", index=False)
print(f"  {len(jsd)} pair-week observations")

print("\nFitting JSD trends...")
jsd_trends = compute_jsd_trends(jsd)
jsd_trends.to_parquet(ANALYSIS_DIR / "jsd_trends.parquet", index=False)

n_diverging = (jsd_trends["slope"] > 0).sum()
n_sig = ((jsd_trends["slope"] > 0) & (jsd_trends["slope_pvalue"] < 0.05)).sum()
print(f"  {n_diverging}/{len(jsd_trends)} pairs diverging, {n_sig} significant")

print("\nMean JSD per week...")
mean_jsd = compute_mean_jsd_per_week(jsd)
mean_jsd.to_parquet(ANALYSIS_DIR / "mean_jsd_per_week.parquet", index=False)
print(mean_jsd.to_string())

print("\nComputing embedding-space divergence...")
emb_div = compute_embedding_divergence(EMB_DIR, SELECTED)
emb_div.to_parquet(ANALYSIS_DIR / "embedding_divergence.parquet", index=False)

print("\nDone.")
