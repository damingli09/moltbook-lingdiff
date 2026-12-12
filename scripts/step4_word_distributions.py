"""Step 4: Compute weekly word frequency distributions per submolt."""
import json
import yaml
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.data.loaders import load_posts
from dialects.features.word_dist import (
    build_global_vocabulary,
    compute_weekly_word_distributions,
    compute_tfidf_weekly,
)

BASE = Path(__file__).resolve().parents[1]

with open(BASE / "configs" / "convergence.yaml") as f:
    cfg = yaml.safe_load(f)

SELECTED_PATH = BASE / "data" / "analysis" / "selected_submolts.json"
with open(SELECTED_PATH) as f:
    selected = json.load(f)

WORD_DIST_DIR = BASE / "data" / "features" / "word_distributions"

print("=== Step 4: Word Distributions ===")

posts = load_posts(columns=["id", "agent_id", "submolt", "content", "created_at"])

div_cfg = cfg["divergence"]
print("\nBuilding vocabulary...")
vocab = build_global_vocabulary(
    posts, selected,
    vocab_size=div_cfg["vocabulary_size"],
    remove_stopwords=div_cfg["stopword_removal"],
)

print("\nComputing weekly distributions...")
compute_weekly_word_distributions(posts, selected, vocab, WORD_DIST_DIR)

print("\nComputing TF-IDF...")
compute_tfidf_weekly(WORD_DIST_DIR, selected)

print("\nDone.")
