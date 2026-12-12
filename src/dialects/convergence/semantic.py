import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import statsmodels.api as sm


def compute_within_submolt_convergence(
    embeddings_dir: Path,
    selected_submolts_path: Path,
    sample_size: int = 1000,
    min_posts: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    rng = np.random.default_rng(seed)
    records = []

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

        for year_week, group in meta.groupby("year_week"):
            idx = group.index.values
            if len(idx) < min_posts:
                continue

            if len(idx) > sample_size:
                idx = rng.choice(idx, sample_size, replace=False)

            week_embs = embs[idx]
            sim_matrix = cosine_similarity(week_embs)
            triu_idx = np.triu_indices(len(week_embs), k=1)
            pairwise_sims = sim_matrix[triu_idx]

            records.append({
                "submolt": submolt,
                "year_week": year_week,
                "mean_similarity": float(pairwise_sims.mean()),
                "std_similarity": float(pairwise_sims.std()),
                "p10_similarity": float(np.percentile(pairwise_sims, 10)),
                "p90_similarity": float(np.percentile(pairwise_sims, 90)),
                "n_posts": len(group),
                "n_pairs": len(pairwise_sims),
            })

    df = pd.DataFrame(records)
    df = df.sort_values(["submolt", "year_week"]).reset_index(drop=True)
    return df


def fit_convergence_trends(convergence_df: pd.DataFrame) -> pd.DataFrame:
    results = []

    for submolt, group in convergence_df.groupby("submolt"):
        group = group.sort_values("year_week").reset_index(drop=True)
        if len(group) < 4:
            continue

        t = np.arange(len(group))
        y = group["mean_similarity"].values

        X = sm.add_constant(t)
        model = sm.OLS(y, X).fit(cov_type="HC3")

        results.append({
            "submolt": submolt,
            "slope": model.params[1],
            "slope_se": model.bse[1],
            "slope_pvalue": model.pvalues[1],
            "intercept": model.params[0],
            "r_squared": model.rsquared,
            "n_weeks": len(group),
        })

    return pd.DataFrame(results)


def compute_agent_centroid_convergence(
    embeddings_dir: Path,
    selected_submolts_path: Path,
    min_agents_per_week: int = 5,
) -> pd.DataFrame:
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    records = []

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

        meta = meta.dropna(subset=["agent_id"])

        for year_week, group in meta.groupby("year_week"):
            idx = group.index.values
            week_embs = embs[idx]
            agents = group["agent_id"].values.astype(str)

            submolt_centroid = week_embs.mean(axis=0, keepdims=True)

            unique_agents = np.unique(agents)
            if len(unique_agents) < min_agents_per_week:
                continue

            agent_dists = []
            for agent in unique_agents:
                agent_mask = agents == agent
                if agent_mask.sum() < 2:
                    continue
                agent_centroid = week_embs[agent_mask].mean(axis=0, keepdims=True)
                dist = cosine_similarity(agent_centroid, submolt_centroid)[0, 0]
                agent_dists.append(dist)

            if len(agent_dists) < min_agents_per_week:
                continue

            records.append({
                "submolt": submolt,
                "year_week": year_week,
                "mean_agent_to_centroid": float(np.mean(agent_dists)),
                "std_agent_to_centroid": float(np.std(agent_dists)),
                "n_agents": len(agent_dists),
            })

    return pd.DataFrame(records)
