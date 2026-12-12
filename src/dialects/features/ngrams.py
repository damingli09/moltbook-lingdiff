import re
import pandas as pd
import numpy as np
from tqdm import tqdm


def tokenize_simple(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    return re.findall(r"\b\w+\b", text.lower())


def extract_opening_ngrams_fast(
    df: pd.DataFrame,
    text_col: str = "content",
    n: int = 3,
    opening_tokens: int = 8,
) -> pd.DataFrame:
    def _get_opening_ngrams(text):
        tokens = tokenize_simple(text)
        if len(tokens) < n:
            return []
        opening = tokens[:opening_tokens]
        return [" ".join(opening[i : i + n]) for i in range(len(opening) - n + 1)]

    df = df.dropna(subset=[text_col]).copy()
    print(f"Extracting opening {n}-grams from {len(df):,} texts...")
    df["_ngrams"] = df[text_col].apply(_get_opening_ngrams)
    df = df[df["_ngrams"].str.len() > 0]
    result = df[["id", "agent_id", "_ngrams"]].explode("_ngrams").rename(
        columns={"_ngrams": "ngram"},
    )
    result = result.reset_index(drop=True)
    print(f"Extracted {len(result):,} opening {n}-grams")
    return result


def compute_submolt_ngram_frequencies(
    posts_df: pd.DataFrame,
    ngrams_df: pd.DataFrame,
    time_resolution: str = "W",
) -> pd.DataFrame:
    merged = ngrams_df.merge(
        posts_df[["id", "submolt", "created_at"]],
        on="id",
        how="left",
    )
    merged["period"] = merged["created_at"].dt.to_period(time_resolution)

    freq = merged.groupby(["submolt", "period", "ngram"]).agg(
        count=("id", "count"),
        unique_agents=("agent_id", "nunique"),
    ).reset_index()

    total_per = merged.groupby(["submolt", "period"]).size().reset_index(name="total")
    freq = freq.merge(total_per, on=["submolt", "period"])
    freq["fraction"] = freq["count"] / freq["total"]

    return freq
