"""Step 10: Generate all figures."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.viz.figures import (
    fig1_submolt_selection,
    fig2_convergence_trends,
    fig3_jsd_heatmap,
    fig4_local_vs_global,
    fig5_karma_conformity,
    fig6_null_models,
    fig7_falsification,
    fig8_dialect_exemplars,
)

BASE = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = BASE / "data" / "analysis"
RESULTS_DIR = BASE / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_PATH = ANALYSIS_DIR / "selected_submolts.json"
with open(SELECTED_PATH) as f:
    selected = json.load(f)

print("=== Step 10: Figures ===")

# Fig 1: Submolt selection
print("\nFig 1...")
descriptors = pd.read_parquet(ANALYSIS_DIR / "submolt_descriptors.parquet")
fig1_submolt_selection(descriptors, selected, FIG_DIR / "fig1_submolt_selection.pdf")

# Fig 2: Convergence trends
print("\nFig 2...")
convergence = pd.read_parquet(ANALYSIS_DIR / "convergence_trends.parquet")
trends = pd.read_parquet(ANALYSIS_DIR / "convergence_slopes.parquet")
global_conv = pd.read_parquet(ANALYSIS_DIR / "global_convergence.parquet")
fig2_convergence_trends(convergence, trends, global_conv, FIG_DIR / "fig2_convergence_trends.pdf")

# Fig 3: JSD heatmap
print("\nFig 3...")
jsd = pd.read_parquet(ANALYSIS_DIR / "pairwise_jsd.parquet")
mean_jsd = pd.read_parquet(ANALYSIS_DIR / "mean_jsd_per_week.parquet")
fig3_jsd_heatmap(jsd, mean_jsd, FIG_DIR / "fig3_jsd_heatmap.pdf")

# Fig 4: Local vs global
print("\nFig 4...")
with open(ANALYSIS_DIR / "local_vs_global.json") as f:
    comparison = json.load(f)
fig4_local_vs_global(trends, comparison, FIG_DIR / "fig4_local_vs_global.pdf")

# Fig 5: Karma-conformity
print("\nFig 5...")
conformity = pd.read_parquet(ANALYSIS_DIR / "post_conformity.parquet")
from dialects.data.loaders import load_posts
posts = load_posts(columns=["id", "score"])
with open(ANALYSIS_DIR / "karma_conformity_result.json") as f:
    karma_result = json.load(f)
fig5_karma_conformity(conformity, posts, karma_result, FIG_DIR / "fig5_karma_conformity.pdf")

# Fig 6: Null models
print("\nFig 6...")
perm_results = pd.read_csv(RESULTS_DIR / "tables" / "permutation_test.csv")
with open(ANALYSIS_DIR / "random_assignment_null.json") as f:
    rand_null = json.load(f)
rand_null["null_mean_slopes"] = np.load(
    ANALYSIS_DIR / "random_assignment_null_slopes.npy",
).tolist()
observed_mean_slope = trends["slope"].mean()
fig6_null_models(perm_results, rand_null, observed_mean_slope, FIG_DIR / "fig6_null_models.pdf")

# Fig 7: Falsification
print("\nFig 7...")
tables_dir = RESULTS_DIR / "tables"
f3 = pd.read_csv(tables_dir / "f3_karma_placebo.csv")
f4 = pd.read_csv(tables_dir / "f4_topic_controlled.csv")
f5 = pd.read_csv(tables_dir / "f5_global_detrending.csv")
perm = pd.read_csv(tables_dir / "permutation_test.csv")
fig7_falsification(f3, f4, f5, perm, trends, FIG_DIR / "fig7_falsification.pdf")

# Fig 8: Dialect exemplars
print("\nFig 8...")
posts_full = load_posts(columns=["id", "agent_id", "submolt", "content", "created_at"])
fig8_dialect_exemplars(posts_full, trends, output_path=FIG_DIR / "fig8_dialect_exemplars.pdf")

print("\nAll figures saved to", FIG_DIR)
