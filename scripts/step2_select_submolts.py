"""Step 2: Select submolts via eligibility criteria."""
import yaml
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.data.loaders import load_posts, load_comments
from dialects.selection.submolt_picker import run_selection

BASE = Path(__file__).resolve().parents[1]

with open(BASE / "configs" / "submolt_selection.yaml") as f:
    cfg = yaml.safe_load(f)

print("=== Step 2: Select Submolts ===")
posts = load_posts(columns=["id", "agent_id", "submolt", "created_at"])
comments = load_comments(columns=["id", "post_id", "agent_id"])

selected = run_selection(
    posts_df=posts,
    comments_df=comments,
    cfg=cfg,
    output_dir=BASE / "data" / "analysis",
)

print(f"\nSelected submolts: {selected}")
