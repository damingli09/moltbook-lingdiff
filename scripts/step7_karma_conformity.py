"""Step 7: Karma-conformity analysis."""
import json
import yaml
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.data.loaders import load_posts
from dialects.convergence.karma import compute_post_conformity, run_karma_conformity_regression

BASE = Path(__file__).resolve().parents[1]

with open(BASE / "configs" / "convergence.yaml") as f:
    cfg = yaml.safe_load(f)

EMB_DIR = BASE / "data" / "embeddings"
SELECTED = BASE / "data" / "analysis" / "selected_submolts.json"
ANALYSIS_DIR = BASE / "data" / "analysis"

print("=== Step 7: Karma-Conformity ===")

print("\nComputing post conformity...")
conformity = compute_post_conformity(EMB_DIR, SELECTED)
conformity.to_parquet(ANALYSIS_DIR / "post_conformity.parquet", index=False)
print(f"  {len(conformity):,} posts with conformity scores")

print("\nRunning karma-conformity regression...")
posts = load_posts(columns=["id", "score", "content_length", "token_count", "created_at", "submolt"])
result, model = run_karma_conformity_regression(
    conformity, posts,
    min_agent_posts=cfg["karma"]["min_agent_posts"],
)

print(f"\n  conformity coef: {result['conformity_coef']:.4f} (p={result['conformity_pvalue']:.4f})")
print(f"  CI: [{result['conformity_ci_lower']:.4f}, {result['conformity_ci_upper']:.4f}]")
print(f"  R²: {result['r_squared']:.4f}")
print(f"  N: {result['n_obs']:,} posts, {result['n_agents']:,} agents")

with open(ANALYSIS_DIR / "karma_conformity_result.json", "w") as f:
    json.dump(result, f, indent=2)

print("\nDone.")
