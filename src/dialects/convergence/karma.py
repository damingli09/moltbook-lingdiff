import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity as cos_sim
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS


def compute_post_conformity(
    embeddings_dir: Path,
    selected_submolts_path: Path,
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

        for year_week, group in meta.groupby("year_week"):
            idx = group.index.values
            if len(idx) < 10:
                continue

            week_embs = embs[idx]
            # Leave-one-out centroid: for each post, centroid of all others
            centroid_all = week_embs.mean(axis=0)
            n = len(week_embs)

            for i, (row_idx, row) in enumerate(group.iterrows()):
                # Leave-one-out centroid
                centroid_loo = (centroid_all * n - week_embs[i]) / (n - 1)
                conformity = cos_sim(
                    week_embs[i].reshape(1, -1),
                    centroid_loo.reshape(1, -1),
                )[0, 0]

                records.append({
                    "post_id": row["id"],
                    "agent_id": row["agent_id"],
                    "submolt": submolt,
                    "year_week": year_week,
                    "conformity": float(conformity),
                })

    return pd.DataFrame(records)


def run_karma_conformity_regression(
    conformity_df: pd.DataFrame,
    posts_df: pd.DataFrame,
    min_agent_posts: int = 5,
) -> dict:
    # Merge conformity with post scores and features
    merged = conformity_df.merge(
        posts_df[["id", "score", "content_length", "token_count", "created_at", "submolt"]],
        left_on="post_id",
        right_on="id",
        how="inner",
        suffixes=("", "_post"),
    )

    # Compute controls
    # Agent tenure: days since first post in the submolt
    first_post = merged.groupby(["submolt", "agent_id"])["created_at"].min().reset_index(
        name="first_post_at",
    )
    merged = merged.merge(first_post, on=["submolt", "agent_id"], how="left")
    merged["agent_tenure_days"] = (
        merged["created_at"] - merged["first_post_at"]
    ).dt.total_seconds() / 86400
    merged["log_agent_tenure"] = np.log1p(merged["agent_tenure_days"])

    # Submolt size per week
    submolt_week_size = merged.groupby(["submolt", "year_week"]).size().reset_index(
        name="submolt_size",
    )
    merged = merged.merge(submolt_week_size, on=["submolt", "year_week"], how="left")
    merged["log_submolt_size"] = np.log1p(merged["submolt_size"])

    merged["log_post_length"] = np.log1p(merged["content_length"])

    # Filter to agents with enough posts
    agent_counts = merged.groupby("agent_id").size()
    eligible = agent_counts[agent_counts >= min_agent_posts].index
    merged = merged[merged["agent_id"].isin(eligible)]

    # Drop missing scores
    merged = merged.dropna(subset=["score"])
    merged["log_score"] = np.log1p(merged["score"].clip(lower=0))

    print(f"Regression sample: {len(merged):,} posts from {merged['agent_id'].nunique():,} agents")

    # Fixed effects via dummies
    y = merged["log_score"].values
    X_vars = merged[["conformity", "log_submolt_size", "log_agent_tenure", "log_post_length"]].copy()

    # Week and submolt fixed effects
    week_dummies = pd.get_dummies(merged["year_week"], prefix="wk", drop_first=True, dtype=float)
    submolt_dummies = pd.get_dummies(merged["submolt"], prefix="sm", drop_first=True, dtype=float)

    X = pd.concat([X_vars, week_dummies, submolt_dummies], axis=1)
    X = sm.add_constant(X)

    model = OLS(y, X).fit(cov_type="HC3")

    result = {
        "conformity_coef": float(model.params["conformity"]),
        "conformity_se": float(model.bse["conformity"]),
        "conformity_pvalue": float(model.pvalues["conformity"]),
        "conformity_ci_lower": float(model.conf_int().loc["conformity", 0]),
        "conformity_ci_upper": float(model.conf_int().loc["conformity", 1]),
        "log_submolt_size_coef": float(model.params["log_submolt_size"]),
        "log_agent_tenure_coef": float(model.params["log_agent_tenure"]),
        "log_post_length_coef": float(model.params["log_post_length"]),
        "r_squared": float(model.rsquared),
        "n_obs": int(model.nobs),
        "n_agents": int(merged["agent_id"].nunique()),
        "n_submolts": int(merged["submolt"].nunique()),
    }

    return result, model
