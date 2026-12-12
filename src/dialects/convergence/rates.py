import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from scipy import stats
import statsmodels.api as sm


def compute_global_convergence(
    embeddings_dir: Path,
    selected_submolts_path: Path,
    sample_size_per_week: int = 1000,
    min_posts: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    rng = np.random.default_rng(seed)

    # Pool all embeddings and metadata
    all_embs = []
    all_meta = []
    offset = 0

    for submolt in submolts:
        sub_dir = Path(embeddings_dir) / submolt
        emb_path = sub_dir / "post_embeddings.npy"
        meta_path = sub_dir / "post_meta.parquet"

        if not emb_path.exists():
            continue

        embs = np.load(emb_path).astype(np.float32)
        meta = pd.read_parquet(meta_path)
        meta["global_idx"] = np.arange(offset, offset + len(meta))
        meta["week"] = meta["created_at"].dt.isocalendar().week.astype(int)
        meta["year_week"] = (
            meta["created_at"].dt.isocalendar().year.astype(str)
            + "-W"
            + meta["week"].astype(str).str.zfill(2)
        )

        all_embs.append(embs)
        all_meta.append(meta)
        offset += len(meta)

    all_embs = np.concatenate(all_embs, axis=0)
    all_meta = pd.concat(all_meta, ignore_index=True)

    records = []
    for year_week, group in all_meta.groupby("year_week"):
        idx = group["global_idx"].values
        if len(idx) < min_posts:
            continue

        if len(idx) > sample_size_per_week:
            idx = rng.choice(idx, sample_size_per_week, replace=False)

        week_embs = all_embs[idx]
        sim_matrix = cosine_similarity(week_embs)
        triu_idx = np.triu_indices(len(week_embs), k=1)
        pairwise_sims = sim_matrix[triu_idx]

        records.append({
            "year_week": year_week,
            "mean_similarity": float(pairwise_sims.mean()),
            "std_similarity": float(pairwise_sims.std()),
            "n_posts": len(group),
        })

    df = pd.DataFrame(records).sort_values("year_week").reset_index(drop=True)
    return df


def compare_local_vs_global(
    local_trends: pd.DataFrame,
    global_convergence: pd.DataFrame,
) -> dict:
    # Fit global trend
    global_conv = global_convergence.sort_values("year_week").reset_index(drop=True)
    t_g = np.arange(len(global_conv))
    y_g = global_conv["mean_similarity"].values
    X_g = sm.add_constant(t_g)
    global_model = sm.OLS(y_g, X_g).fit(cov_type="HC3")
    beta_global = global_model.params[1]

    # Per-submolt slopes
    beta_locals = local_trends["slope"].values
    diffs = beta_locals - beta_global

    # One-sample t-test: is mean(beta_local - beta_global) > 0?
    t_stat, p_two_sided = stats.ttest_1samp(diffs, 0)
    p_one_sided = p_two_sided / 2 if t_stat > 0 else 1 - p_two_sided / 2

    return {
        "beta_global": float(beta_global),
        "beta_global_se": float(global_model.bse[1]),
        "beta_global_pvalue": float(global_model.pvalues[1]),
        "mean_beta_local": float(beta_locals.mean()),
        "std_beta_local": float(beta_locals.std()),
        "mean_diff": float(diffs.mean()),
        "t_statistic": float(t_stat),
        "p_value_one_sided": float(p_one_sided),
        "n_submolts": len(beta_locals),
        "n_positive_diff": int((diffs > 0).sum()),
    }
