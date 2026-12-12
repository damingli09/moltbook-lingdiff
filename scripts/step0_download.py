"""Step 0: Download Moltbook data from HuggingFace."""
import yaml
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.data.download import download_all

BASE = Path(__file__).resolve().parents[1]

with open(BASE / "configs" / "data.yaml") as f:
    cfg = yaml.safe_load(f)

print("=== Step 0: Download ===")
paths = download_all(
    repo_id=cfg["hf_repo"],
    subsets=cfg["subsets"],
    output_dir=BASE / cfg["raw_dir"],
)
print(f"\nDownloaded {len(paths)} subsets")
