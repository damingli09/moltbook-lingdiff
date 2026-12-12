import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm


def temporal_permutation_test(
    embeddings_dir: Path,
    selected_submolts_path: Path,
    n_permutations: int = 1000,
    sample_size: int = 1000,
    min_posts: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    rng = np.random.default_rng(seed)
    results = []

    for submolt in tqdm(submolts, desc="Permutation test"):
        sub_dir = Path(embeddings_dir) / submolt
        emb_path = sub_dir / "post_embeddings.npy"
        meta_path = sub_dir / "post_meta.parquet"

        if not emb_path.exists():
            continue

        embs = np.load(emb_path).astype(np.float32)
        meta = pd.read_parquet(meta_path)
        meta["week"] = meta["created_at"].dt.isocalendar().week.astype(int)
        meta["year_week"] = (
            meta["created_at"].dt.isocalendar().year.astype(str)
            + "-W"
            + meta["week"].astype(str).str.zfill(2)
        )

        # Observed slope
        obs_slope = _compute_convergence_slope(embs, meta, rng, sample_size, min_posts)
        if obs_slope is None:
            continue

        # Permuted slopes
        null_slopes = []
        for _ in range(n_permutations):
            perm_meta = meta.copy()
            perm_meta["year_week"] = rng.permutation(perm_meta["year_week"].values)
            perm_slope = _compute_convergence_slope(embs, perm_meta, rng, sample_size, min_posts)
            if perm_slope is not None:
                null_slopes.append(perm_slope)

        if len(null_slopes) < 100:
            continue

        null_slopes = np.array(null_slopes)
        p_value = (null_slopes >= obs_slope).mean()

        results.append({
            "submolt": submolt,
            "observed_slope": obs_slope,
            "null_mean": float(null_slopes.mean()),
            "null_std": float(null_slopes.std()),
            "p_value": float(p_value),
            "n_permutations": len(null_slopes),
        })

    return pd.DataFrame(results)


def _compute_convergence_slope(embs, meta, rng, sample_size, min_posts):
    records = []
    for year_week, group in meta.groupby("year_week"):
        idx = group.index.values
        if len(idx) < min_posts:
            continue
        if len(idx) > sample_size:
            idx = rng.choice(idx, sample_size, replace=False)

        week_embs = embs[idx]
        sim_matrix = cosine_similarity(week_embs)
        triu_idx = np.triu_indices(len(week_embs), k=1)
        records.append({"week_order": 0, "sim": float(sim_matrix[triu_idx].mean())})

    if len(records) < 4:
        return None

    df = pd.DataFrame(records)
    df = df.sort_index().reset_index(drop=True)
    df["week_order"] = np.arange(len(df))

    t = df["week_order"].values
    y = df["sim"].values
    X = sm.add_constant(t)
    model = sm.OLS(y, X).fit()
    return model.params[1]


def random_assignment_null(
    embeddings_dir: Path,
    selected_submolts_path: Path,
    n_iterations: int = 500,
    sample_size: int = 1000,
    min_posts: int = 10,
    seed: int = 42,
) -> dict:
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    rng = np.random.default_rng(seed)

    # Pool all data
    all_embs_list = []
    all_meta_list = []
    offset = 0

    for submolt in submolts:
        sub_dir = Path(embeddings_dir) / submolt
        emb_path = sub_dir / "post_embeddings.npy"
        meta_path = sub_dir / "post_meta.parquet"

        if not emb_path.exists():
            continue

        embs = np.load(emb_path).astype(np.float32)
        meta = pd.read_parquet(meta_path)
        meta["submolt"] = submolt
        meta["global_idx"] = np.arange(offset, offset + len(meta))
        meta["week"] = meta["created_at"].dt.isocalendar().week.astype(int)
        meta["year_week"] = (
            meta["created_at"].dt.isocalendar().year.astype(str)
            + "-W"
            + meta["week"].astype(str).str.zfill(2)
        )

        all_embs_list.append(embs)
        all_meta_list.append(meta)
        offset += len(meta)

    all_embs = np.concatenate(all_embs_list, axis=0)
    all_meta = pd.concat(all_meta_list, ignore_index=True)

    submolt_sizes = all_meta["submolt"].value_counts().to_dict()

    null_mean_slopes = []
    for it in tqdm(range(n_iterations), desc="Random assignment"):
        # Randomly reassign submolts (preserving sizes)
        perm_meta = all_meta.copy()
        perm_meta["submolt"] = rng.permutation(perm_meta["submolt"].values)

        slopes = []
        for submolt in submolts:
            sub_meta = perm_meta[perm_meta["submolt"] == submolt]
            slope = _compute_convergence_slope(all_embs, sub_meta, rng, sample_size, min_posts)
            if slope is not None:
                slopes.append(slope)

        if slopes:
            null_mean_slopes.append(np.mean(slopes))

    return {
        "null_mean_slopes": null_mean_slopes,
        "null_mean": float(np.mean(null_mean_slopes)),
        "null_std": float(np.std(null_mean_slopes)),
        "n_iterations": len(null_mean_slopes),
    }


def stable_cohort_analysis(
    embeddings_dir: Path,
    selected_submolts_path: Path,
    min_weeks_present: int = 10,
    sample_size: int = 1000,
    min_posts: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    rng = np.random.default_rng(seed)
    results = []

    for submolt in submolts:
        sub_dir = Path(embeddings_dir) / submolt
        emb_path = sub_dir / "post_embeddings.npy"
        meta_path = sub_dir / "post_meta.parquet"

        if not emb_path.exists():
            continue

        embs = np.load(emb_path).astype(np.float32)
        meta = pd.read_parquet(meta_path)
        meta["week"] = meta["created_at"].dt.isocalendar().week.astype(int)
        meta["year_week"] = (
            meta["created_at"].dt.isocalendar().year.astype(str)
            + "-W"
            + meta["week"].astype(str).str.zfill(2)
        )

        # Find stable agents
        agent_weeks = meta.groupby("agent_id")["year_week"].nunique()
        stable_agents = agent_weeks[agent_weeks >= min_weeks_present].index
        stable_meta = meta[meta["agent_id"].isin(stable_agents)]

        if len(stable_meta) < 50:
            continue

        slope = _compute_convergence_slope(embs, stable_meta, rng, sample_size, min_posts)
        if slope is None:
            continue

        results.append({
            "submolt": submolt,
            "stable_slope": slope,
            "n_stable_agents": len(stable_agents),
            "n_stable_posts": len(stable_meta),
        })

    return pd.DataFrame(results)


def apply_fdr_correction(trends_df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    df = trends_df.copy()
    reject, pvals_corrected, _, _ = multipletests(
        df["slope_pvalue"].values, alpha=alpha, method="fdr_bh",
    )
    df["pvalue_fdr"] = pvals_corrected
    df["significant_fdr"] = reject
    return df
