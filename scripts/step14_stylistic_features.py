"""Step 14: Extract stylistic features for all posts in selected submolts."""
import json
import numpy as np
import pandas as pd
from pathlib import Path

from dialects.features.stylistic import (
    extract_stylistic_features_for_submolt,
    load_function_words,
    FEATURE_NAMES,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main():
    posts = pd.read_parquet(DATA / "clean" / "posts.parquet")
    posts["created_at"] = pd.to_datetime(posts["created_at"], utc=True)

    with open(DATA / "analysis" / "selected_submolts.json") as f:
        submolts = json.load(f)

    function_words = load_function_words(ROOT / "configs" / "function_words.txt")
    output_dir = DATA / "features" / "stylistic"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Extracting stylistic features for {len(submolts)} submolts")
    print(f"Features: {FEATURE_NAMES}")

    for submolt in submolts:
        features, meta = extract_stylistic_features_for_submolt(
            posts, submolt, function_words,
        )
        np.savez_compressed(
            output_dir / f"{submolt}_stylistic.npz",
            features=features,
            feature_names=np.array(FEATURE_NAMES),
        )
        meta.to_parquet(output_dir / f"{submolt}_meta.parquet", index=False)
        print(f"  {submolt}: {features.shape[0]} posts, {features.shape[1]} features")

    print(f"Stylistic features saved to {output_dir}")


if __name__ == "__main__":
    main()
