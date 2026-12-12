"""Shared helpers for reviewer-feedback experiments."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "src"))

DATA = BASE / "data"
EMB_DIR = DATA / "embeddings"
ANALYSIS_DIR = DATA / "analysis"
RESULTS = BASE / "experiments" / "results"
SELECTED_PATH = ANALYSIS_DIR / "selected_submolts.json"


def load_selected_submolts() -> list[str]:
    with open(SELECTED_PATH) as f:
        return json.load(f)


def load_submolt_embeddings(submolt: str, kind: str = "post"):
    """Return (embeddings float32, meta DataFrame with year_week column) or None."""
    sub_dir = EMB_DIR / submolt
    emb_path = sub_dir / f"{kind}_embeddings.npy"
    meta_path = sub_dir / f"{kind}_meta.parquet"
    if not emb_path.exists():
        return None

    embs = np.load(emb_path).astype(np.float32)
    meta = pd.read_parquet(meta_path)
    iso = meta["created_at"].dt.isocalendar()
    meta["year_week"] = (
        iso["year"].astype(str) + "-W" + iso["week"].astype(int).astype(str).str.zfill(2)
    )
    return embs, meta


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def week_order(meta: pd.DataFrame) -> dict[str, int]:
    weeks = sorted(meta["year_week"].unique())
    return {w: i for i, w in enumerate(weeks)}
