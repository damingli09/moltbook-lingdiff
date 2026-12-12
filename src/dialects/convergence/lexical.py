import json
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations
from scipy.spatial.distance import jensenshannon
import statsmodels.api as sm


def compute_pairwise_jsd(
    word_dist_dir: Path,
    selected_submolts_path: Path,
    smoothing_alpha: float = 1e-6,
) -> pd.DataFrame:
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    # Load all distributions
    submolt_data = {}
    for submolt in submolts:
        npz_path = Path(word_dist_dir) / f"{submolt}_weekly.npz"
        if not npz_path.exists():
            continue
        data = np.load(npz_path, allow_pickle=True)
        submolt_data[submolt] = {
            "year_weeks": data["year_weeks"],
            "freq": data["freq"],
        }

    # Find common weeks
    all_weeks = set()
    for data in submolt_data.values():
        all_weeks.update(data["year_weeks"].tolist())
    common_weeks = sorted(all_weeks)

    records = []
    for week in common_weeks:
        for s1, s2 in combinations(submolt_data.keys(), 2):
            d1 = submolt_data[s1]
            d2 = submolt_data[s2]

            idx1 = np.where(d1["year_weeks"] == week)[0]
            idx2 = np.where(d2["year_weeks"] == week)[0]

            if len(idx1) == 0 or len(idx2) == 0:
                continue

            p1 = d1["freq"][idx1[0]] + smoothing_alpha
            p2 = d2["freq"][idx2[0]] + smoothing_alpha
            p1 = p1 / p1.sum()
            p2 = p2 / p2.sum()

            # jensenshannon returns sqrt(JSD); square for JSD
            jsd = jensenshannon(p1, p2) ** 2

            records.append({
                "year_week": week,
                "submolt_1": s1,
                "submolt_2": s2,
                "jsd": float(jsd),
            })

    return pd.DataFrame(records)


def compute_jsd_trends(jsd_df: pd.DataFrame) -> pd.DataFrame:
    results = []

    # Per-pair trends
    for (s1, s2), group in jsd_df.groupby(["submolt_1", "submolt_2"]):
        group = group.sort_values("year_week").reset_index(drop=True)
        if len(group) < 4:
            continue

        t = np.arange(len(group))
        y = group["jsd"].values
        X = sm.add_constant(t)
        model = sm.OLS(y, X).fit(cov_type="HC3")

        results.append({
            "submolt_1": s1,
            "submolt_2": s2,
            "slope": model.params[1],
            "slope_se": model.bse[1],
            "slope_pvalue": model.pvalues[1],
            "intercept": model.params[0],
            "r_squared": model.rsquared,
            "n_weeks": len(group),
        })

    return pd.DataFrame(results)


def compute_mean_jsd_per_week(jsd_df: pd.DataFrame) -> pd.DataFrame:
    return jsd_df.groupby("year_week").agg(
        mean_jsd=("jsd", "mean"),
        std_jsd=("jsd", "std"),
        n_pairs=("jsd", "count"),
    ).reset_index().sort_values("year_week")


def compute_embedding_divergence(
    embeddings_dir: Path,
    selected_submolts_path: Path,
) -> pd.DataFrame:
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim

    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    # Compute per-submolt per-week centroids
    centroids = {}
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
            centroid = embs[idx].mean(axis=0)
            centroids.setdefault(submolt, {})[year_week] = centroid

    records = []
    all_weeks = sorted(
        set(w for sub_weeks in centroids.values() for w in sub_weeks),
    )

    for week in all_weeks:
        for s1, s2 in combinations(centroids.keys(), 2):
            if week not in centroids[s1] or week not in centroids[s2]:
                continue

            c1 = centroids[s1][week].reshape(1, -1)
            c2 = centroids[s2][week].reshape(1, -1)
            cos_dist = 1.0 - cos_sim(c1, c2)[0, 0]

            records.append({
                "year_week": week,
                "submolt_1": s1,
                "submolt_2": s2,
                "cosine_distance": float(cos_dist),
            })

    return pd.DataFrame(records)
