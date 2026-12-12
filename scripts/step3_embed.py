"""Step 3: Embed posts and comments for selected submolts."""
import yaml
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.features.embeddings import embed_submolt_posts, embed_submolt_comments

BASE = Path(__file__).resolve().parents[1]

with open(BASE / "configs" / "embedding.yaml") as f:
    cfg = yaml.safe_load(f)

CLEAN_DIR = BASE / "data" / "clean"
EMB_DIR = BASE / "data" / "embeddings"
SELECTED = BASE / "data" / "analysis" / "selected_submolts.json"

print("=== Step 3: Embed ===")

print("\n--- Posts ---")
embed_submolt_posts(
    posts_path=CLEAN_DIR / "posts.parquet",
    selected_submolts_path=SELECTED,
    output_dir=EMB_DIR,
    model_name=cfg["model_name"],
    batch_size=cfg["batch_size"],
    device=cfg["device"],
    chunk_size=cfg["chunk_size"],
)

if cfg.get("embed_comments", False):
    print("\n--- Comments ---")
    embed_submolt_comments(
        comments_path=CLEAN_DIR / "comments.parquet",
        posts_path=CLEAN_DIR / "posts.parquet",
        selected_submolts_path=SELECTED,
        output_dir=EMB_DIR,
        model_name=cfg["model_name"],
        batch_size=cfg["batch_size"],
        device=cfg["device"],
        chunk_size=cfg["chunk_size"],
    )

print("\nDone.")
