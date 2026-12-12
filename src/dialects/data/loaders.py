"""Convenience loaders for cleaned Moltbook tables.

Scripts call these without a path, so the cleaned-data directory is resolved
relative to the repo root (``<repo>/data/clean``).
"""
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[3]
CLEAN_DIR = BASE / "data" / "clean"


def _load(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    path = CLEAN_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned table not found: {path}. Run step0_download.py and step1_clean.py first."
        )
    return pd.read_parquet(path, columns=columns)


def load_posts(columns: list[str] | None = None) -> pd.DataFrame:
    return _load("posts", columns)


def load_comments(columns: list[str] | None = None) -> pd.DataFrame:
    return _load("comments", columns)


def load_agents(columns: list[str] | None = None) -> pd.DataFrame:
    return _load("agents", columns)


def load_submolts(columns: list[str] | None = None) -> pd.DataFrame:
    return _load("submolts", columns)


def load_word_frequency(columns: list[str] | None = None) -> pd.DataFrame:
    return _load("word_frequency", columns)
