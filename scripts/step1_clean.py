"""Step 1: Clean and deduplicate raw data."""
import yaml
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.data.clean import clean_all

BASE = Path(__file__).resolve().parents[1]

with open(BASE / "configs" / "data.yaml") as f:
    cfg = yaml.safe_load(f)

print("=== Step 1: Clean ===")
results = clean_all(
    raw_dir=BASE / cfg["raw_dir"],
    clean_dir=BASE / cfg["clean_dir"],
)
print(f"\nCleaned {len(results)} tables")
