"""Clean and deduplicate raw Moltbook data.

Raw subsets are the daily-dump concatenations produced by ``download_all``.
Because the archive dumps the full visible state each day, the same post /
comment / agent / submolt appears in many daily files. Cleaning collapses those
duplicates to one canonical row (the latest observation), parses timestamps, and
drops empty-text records.
"""
from pathlib import Path

import pandas as pd

# Per-subset primary key used for deduplication. Subsets keep their most recent
# observation (largest fetched_at / dump_date) so counters like score are current.
DEDUP_KEYS = {
    "posts": "id",
    "comments": "id",
    "agents": "id",
    "submolts": "name",
}


def _parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if col.endswith("_at") or col == "hour":
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df


def _dedup_latest(df: pd.DataFrame, key: str) -> pd.DataFrame:
    if key not in df.columns:
        return df.drop_duplicates()
    sort_cols = [c for c in ("fetched_at", "last_seen_at", "dump_date") if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols)
    return df.drop_duplicates(subset=[key], keep="last").reset_index(drop=True)


def clean_posts(df: pd.DataFrame) -> pd.DataFrame:
    df = _parse_datetimes(df)
    df = _dedup_latest(df, "id")
    df = df[df["created_at"].notna() & df["submolt"].notna()]
    text = df["title"].fillna("").str.strip() + " " + df["content"].fillna("").str.strip()
    df = df[text.str.strip().str.len() > 0]
    df = df.reset_index(drop=True)
    # Derived length features used by downstream engagement/conformity regressions.
    content = df["content"].fillna("")
    df["content_length"] = content.str.len()
    df["token_count"] = content.str.split().str.len().fillna(0).astype(int)
    return df


def clean_comments(df: pd.DataFrame) -> pd.DataFrame:
    df = _parse_datetimes(df)
    df = _dedup_latest(df, "id")
    df = df[df["created_at"].notna() & df["content"].notna()]
    df = df[df["content"].str.strip().str.len() > 0]
    return df.reset_index(drop=True)


def clean_agents(df: pd.DataFrame) -> pd.DataFrame:
    df = _parse_datetimes(df)
    df = _dedup_latest(df, "id")
    return df.reset_index(drop=True)


def clean_submolts(df: pd.DataFrame) -> pd.DataFrame:
    df = _parse_datetimes(df)
    df = _dedup_latest(df, "name")
    return df.reset_index(drop=True)


def clean_word_frequency(df: pd.DataFrame) -> pd.DataFrame:
    df = _parse_datetimes(df)
    # word_frequency is an hourly aggregate; the same (word, hour) can recur across
    # dumps, so keep the max observed count per (word, hour).
    if {"word", "hour", "count"}.issubset(df.columns):
        df = df.sort_values("count").drop_duplicates(subset=["word", "hour"], keep="last")
    return df.reset_index(drop=True)


CLEANERS = {
    "posts": clean_posts,
    "comments": clean_comments,
    "agents": clean_agents,
    "submolts": clean_submolts,
    "word_frequency": clean_word_frequency,
}


def clean_all(raw_dir: Path, clean_dir: Path) -> dict[str, Path]:
    raw_dir = Path(raw_dir)
    clean_dir = Path(clean_dir)
    clean_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for subset, cleaner in CLEANERS.items():
        raw_path = raw_dir / f"{subset}.parquet"
        if not raw_path.exists():
            print(f"  {subset}: raw file missing ({raw_path}), skipping")
            continue

        df = pd.read_parquet(raw_path)
        n_raw = len(df)
        cleaned = cleaner(df)
        out_path = clean_dir / f"{subset}.parquet"
        cleaned.to_parquet(out_path, index=False)
        print(f"  {subset}: {n_raw:,} -> {len(cleaned):,} rows -> {out_path}")
        results[subset] = out_path

    return results
