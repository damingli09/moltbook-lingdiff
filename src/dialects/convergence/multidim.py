"""Multi-dimensional convergence: compute within-submolt convergence across
semantic, lexical, and stylistic dimensions."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import statsmodels.api as sm

from dialects.convergence.semantic import fit_convergence_trends


def compute_stylistic_convergence(
    stylistic_dir: Path,
    selected_submolts_path: Path,
    sample_size: int = 1000,
    min_posts: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute within-submolt stylistic convergence using pairwise cosine
    similarity of stylistic feature vectors per week."""
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    rng = np.random.default_rng(seed)
    records = []

    for submolt in submolts:
        feat_path = stylistic_dir / f"{submolt}_stylistic.npz"
        meta_path = stylistic_dir / f"{submolt}_meta.parquet"
        if not feat_path.exists():
            continue

        features = np.load(feat_path)["features"].astype(np.float32)
        meta = pd.read_parquet(meta_path)

        for year_week, group in meta.groupby("year_week"):
            idx = group.index.values
            if len(idx) < min_posts:
                continue
            if len(idx) > sample_size:
                idx = rng.choice(idx, sample_size, replace=False)

            week_feats = features[idx]
            # Skip if all features are zero (degenerate)
            if week_feats.sum() == 0:
                continue

            sim_matrix = cosine_similarity(week_feats)
            triu_idx = np.triu_indices(len(week_feats), k=1)
            pairwise_sims = sim_matrix[triu_idx]

            records.append({
                "submolt": submolt,
                "year_week": year_week,
                "mean_similarity": float(pairwise_sims.mean()),
                "std_similarity": float(pairwise_sims.std()),
                "n_posts": len(group),
                "dimension": "stylistic",
            })

    return pd.DataFrame(records)


def compute_lexical_convergence(
    word_dist_dir: Path,
    selected_submolts_path: Path,
    embeddings_dir: Path,
    sample_size: int = 1000,
    min_posts: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute within-submolt lexical convergence using cosine similarity
    of per-post TF-IDF-like word frequency vectors.

    For each submolt-week, build per-post word frequency vectors over the
    shared vocabulary, then compute mean pairwise cosine similarity.
    """
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    # Load shared vocabulary
    sample_npz = None
    for submolt in submolts:
        p = word_dist_dir / f"{submolt}_weekly.npz"
        if p.exists():
            sample_npz = np.load(p, allow_pickle=True)
            break
    if sample_npz is None:
        return pd.DataFrame()
    vocabulary = list(sample_npz["vocabulary"])
    word_to_idx = {w: i for i, w in enumerate(vocabulary)}

    from dialects.features.ngrams import tokenize_simple

    rng = np.random.default_rng(seed)
    records = []

    for submolt in submolts:
        meta_path = Path(embeddings_dir) / submolt / "post_meta.parquet"
        if not meta_path.exists():
            continue

        meta = pd.read_parquet(meta_path)
        # We need the post content — load from clean posts via IDs
        # Instead, use the embedding meta which has created_at + agent_id
        # We need to load content separately
        continue_flag = False

        for year_week, group in meta.groupby("year_week"):
            idx = group.index.values
            if len(idx) < min_posts:
                continue
            if len(idx) > sample_size:
                idx = rng.choice(idx, sample_size, replace=False)

            records.append({
                "submolt": submolt,
                "year_week": year_week,
                "n_posts": len(group),
                "dimension": "lexical",
            })

    return pd.DataFrame(records)


def compute_lexical_convergence_from_posts(
    posts_df: pd.DataFrame,
    selected_submolts_path: Path,
    vocabulary: list[str],
    sample_size: int = 1000,
    min_posts: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute within-submolt lexical convergence from raw post text.

    Each post is represented as a word frequency vector over the shared
    vocabulary. We compute mean pairwise cosine similarity per submolt-week.
    """
    from dialects.features.ngrams import tokenize_simple

    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    word_to_idx = {w: i for i, w in enumerate(vocabulary)}
    rng = np.random.default_rng(seed)
    records = []

    sub_posts = posts_df[posts_df["submolt"].isin(submolts)].copy()
    sub_posts["week"] = sub_posts["created_at"].dt.isocalendar().week.astype(int)
    sub_posts["year_week"] = (
        sub_posts["created_at"].dt.isocalendar().year.astype(str)
        + "-W"
        + sub_posts["week"].astype(str).str.zfill(2)
    )

    for submolt in submolts:
        sm_posts = sub_posts[sub_posts["submolt"] == submolt]

        for year_week, group in sm_posts.groupby("year_week"):
            if len(group) < min_posts:
                continue

            sample = group
            if len(group) > sample_size:
                sample = group.sample(n=sample_size, random_state=seed)

            # Build per-post word frequency vectors
            vectors = np.zeros((len(sample), len(vocabulary)), dtype=np.float32)
            for i, (_, row) in enumerate(sample.iterrows()):
                text = str(row.get("content", "")) + " " + str(row.get("title", ""))
                tokens = tokenize_simple(text)
                for token in tokens:
                    if token in word_to_idx:
                        vectors[i, word_to_idx[token]] += 1
                # Normalize to frequency
                total = vectors[i].sum()
                if total > 0:
                    vectors[i] /= total

            # Remove zero vectors
            nonzero_mask = vectors.sum(axis=1) > 0
            vectors = vectors[nonzero_mask]
            if len(vectors) < min_posts:
                continue

            sim_matrix = cosine_similarity(vectors)
            triu_idx = np.triu_indices(len(vectors), k=1)
            pairwise_sims = sim_matrix[triu_idx]

            records.append({
                "submolt": submolt,
                "year_week": year_week,
                "mean_similarity": float(pairwise_sims.mean()),
                "std_similarity": float(pairwise_sims.std()),
                "n_posts": len(vectors),
                "dimension": "lexical",
            })

    return pd.DataFrame(records)


def combine_dimensions(
    semantic_slopes: pd.DataFrame,
    stylistic_convergence: pd.DataFrame,
    lexical_convergence: pd.DataFrame,
) -> pd.DataFrame:
    """Combine convergence slopes from all dimensions into one DataFrame."""
    semantic_slopes = semantic_slopes.copy()
    semantic_slopes["dimension"] = "semantic"

    stylistic_slopes = fit_convergence_trends(stylistic_convergence)
    stylistic_slopes["dimension"] = "stylistic"

    lexical_slopes = fit_convergence_trends(lexical_convergence)
    lexical_slopes["dimension"] = "lexical"

    return pd.concat(
        [semantic_slopes, stylistic_slopes, lexical_slopes],
        ignore_index=True,
    )
