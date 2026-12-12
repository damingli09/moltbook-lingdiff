import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from dialects.features.ngrams import tokenize_simple


def build_global_vocabulary(
    posts_df: pd.DataFrame,
    submolts: list[str],
    vocab_size: int = 10_000,
    remove_stopwords: bool = True,
) -> list[str]:
    sub_posts = posts_df[posts_df["submolt"].isin(submolts)]
    all_tokens = sub_posts["content"].fillna("").apply(tokenize_simple)

    from collections import Counter
    word_counts = Counter()
    for tokens in all_tokens:
        word_counts.update(tokens)

    if remove_stopwords:
        for sw in ENGLISH_STOP_WORDS:
            word_counts.pop(sw, None)

    # Remove very short tokens and pure numbers
    word_counts = {
        w: c for w, c in word_counts.items()
        if len(w) > 2 and not w.isdigit()
    }

    vocab = [w for w, _ in sorted(word_counts.items(), key=lambda x: -x[1])[:vocab_size]]
    print(f"Vocabulary: {len(vocab)} words (from {len(word_counts):,} unique)")
    return vocab


def compute_weekly_word_distributions(
    posts_df: pd.DataFrame,
    submolts: list[str],
    vocabulary: list[str],
    output_dir: Path,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab_set = set(vocabulary)
    word_to_idx = {w: i for i, w in enumerate(vocabulary)}

    sub_posts = posts_df[posts_df["submolt"].isin(submolts)].copy()
    sub_posts["week"] = sub_posts["created_at"].dt.isocalendar().week.astype(int)
    sub_posts["year_week"] = (
        sub_posts["created_at"].dt.isocalendar().year.astype(str)
        + "-W"
        + sub_posts["week"].astype(str).str.zfill(2)
    )

    for submolt in submolts:
        records = []
        sm_posts = sub_posts[sub_posts["submolt"] == submolt]

        for year_week, group in sm_posts.groupby("year_week"):
            counts = np.zeros(len(vocabulary))
            for text in group["content"].fillna(""):
                for token in tokenize_simple(text):
                    if token in word_to_idx:
                        counts[word_to_idx[token]] += 1

            total = counts.sum()
            if total == 0:
                continue

            freq = counts / total

            records.append({
                "year_week": year_week,
                "counts": counts,
                "freq": freq,
                "total_tokens": int(total),
                "n_posts": len(group),
            })

        if records:
            out_path = output_dir / f"{submolt}_weekly.npz"
            np.savez_compressed(
                out_path,
                year_weeks=np.array([r["year_week"] for r in records]),
                counts=np.array([r["counts"] for r in records]),
                freq=np.array([r["freq"] for r in records]),
                total_tokens=np.array([r["total_tokens"] for r in records]),
                n_posts=np.array([r["n_posts"] for r in records]),
                vocabulary=np.array(vocabulary),
            )

    print(f"Word distributions for {len(submolts)} submolts -> {output_dir}")


def compute_tfidf_weekly(
    output_dir: Path,
    submolts: list[str],
):
    output_dir = Path(output_dir)

    for submolt in submolts:
        npz_path = output_dir / f"{submolt}_weekly.npz"
        if not npz_path.exists():
            continue

        data = np.load(npz_path, allow_pickle=True)
        counts = data["counts"]
        n_weeks = counts.shape[0]

        tf = counts / (counts.sum(axis=1, keepdims=True) + 1e-10)
        df_count = (counts > 0).sum(axis=0)
        idf = np.log((n_weeks + 1) / (df_count + 1)) + 1
        tfidf = tf * idf

        tfidf_path = output_dir / f"{submolt}_tfidf.npy"
        np.save(tfidf_path, tfidf.astype(np.float32))
