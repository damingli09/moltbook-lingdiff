"""Direct adaptation test: per-agent trajectory analysis with mixed-effects model.

For each agent, compute distance(post, community centroid) over time and fit:
    distance_to_centroid ~ weeks_since_joining + (1 | agent_id)
Run per-submolt, then pool across submolts with:
    distance_to_centroid ~ weeks_since_joining + (1 | agent_id) + submolt_FE
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity as cos_sim
import statsmodels.api as sm
from statsmodels.regression.mixed_linear_model import MixedLM


def compute_agent_trajectories(
    embeddings_dir: Path,
    selected_submolts_path: Path,
    min_agent_posts: int = 5,
) -> pd.DataFrame:
    """For each agent's post, compute cosine similarity to the submolt centroid
    at that week and track weeks since the agent's first post."""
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

        # Filter to agents with enough posts
        agent_counts = meta.groupby("agent_id").size()
        eligible = agent_counts[agent_counts >= min_agent_posts].index
        meta_eligible = meta[meta["agent_id"].isin(eligible)]

        if len(meta_eligible) < 20:
            continue

        # Compute centroid per week (using ALL posts, not just eligible agents)
        week_centroids = {}
        for year_week, group in meta.groupby("year_week"):
            idx = group.index.values
            if len(idx) >= 5:
                week_centroids[year_week] = embs[idx].mean(axis=0)

        # Week ordering for numeric time
        weeks_sorted = sorted(meta["year_week"].unique())
        week_to_idx = {w: i for i, w in enumerate(weeks_sorted)}

        # Agent first week
        agent_first_week = (
            meta_eligible.groupby("agent_id")["year_week"]
            .min()
            .map(week_to_idx)
        )

        for _, row in meta_eligible.iterrows():
            year_week = row["year_week"]
            if year_week not in week_centroids:
                continue

            agent_id = row["agent_id"]
            first_week_idx = agent_first_week.get(agent_id)
            if first_week_idx is None:
                continue

            current_week_idx = week_to_idx.get(year_week)
            if current_week_idx is None:
                continue

            weeks_since_joining = current_week_idx - first_week_idx

            emb_idx = row.name
            post_emb = embs[emb_idx].reshape(1, -1)
            centroid = week_centroids[year_week].reshape(1, -1)
            sim = float(cos_sim(post_emb, centroid)[0, 0])

            records.append({
                "submolt": submolt,
                "agent_id": str(agent_id),
                "year_week": year_week,
                "weeks_since_joining": weeks_since_joining,
                "similarity_to_centroid": sim,
            })

    return pd.DataFrame(records)


def fit_adaptation_model_pooled(trajectories: pd.DataFrame) -> dict:
    """Fit a mixed-effects model pooling across all submolts:
    similarity_to_centroid ~ weeks_since_joining + submolt_FE + (1 | agent_id)
    """
    df = trajectories.dropna(subset=["similarity_to_centroid", "weeks_since_joining"])
    df = df[df["weeks_since_joining"] >= 0].copy()

    # Fixed effects
    X = df[["weeks_since_joining"]].copy()
    submolt_dummies = pd.get_dummies(df["submolt"], prefix="sm", drop_first=True, dtype=float)
    X = pd.concat([X, submolt_dummies], axis=1)
    X = sm.add_constant(X)

    y = df["similarity_to_centroid"].values
    groups = df["agent_id"].values

    model = MixedLM(y, X, groups=groups)
    result = model.fit(reml=True)

    return {
        "weeks_since_joining_coef": float(result.fe_params["weeks_since_joining"]),
        "weeks_since_joining_se": float(result.bse_fe["weeks_since_joining"]),
        "weeks_since_joining_pvalue": float(result.pvalues["weeks_since_joining"]),
        "weeks_since_joining_ci_lower": float(
            result.conf_int().loc["weeks_since_joining", 0]
        ),
        "weeks_since_joining_ci_upper": float(
            result.conf_int().loc["weeks_since_joining", 1]
        ),
        "intercept": float(result.fe_params["const"]),
        "agent_re_var": float(result.cov_re.iloc[0, 0]),
        "residual_var": float(result.scale),
        "n_obs": int(result.nobs),
        "n_agents": int(df["agent_id"].nunique()),
        "n_submolts": int(df["submolt"].nunique()),
        "log_likelihood": float(result.llf),
        "aic": float(result.aic),
        "bic": float(result.bic),
    }, result


def fit_adaptation_model_per_submolt(trajectories: pd.DataFrame) -> pd.DataFrame:
    """Fit per-submolt OLS adaptation models as a secondary check.
    similarity_to_centroid ~ weeks_since_joining (per submolt)
    """
    results = []
    for submolt, group in trajectories.groupby("submolt"):
        group = group.dropna(subset=["similarity_to_centroid", "weeks_since_joining"])
        group = group[group["weeks_since_joining"] >= 0]
        if len(group) < 20:
            continue

        X = sm.add_constant(group["weeks_since_joining"].values)
        y = group["similarity_to_centroid"].values

        model = sm.OLS(y, X).fit(cov_type="HC3")
        results.append({
            "submolt": submolt,
            "adaptation_slope": model.params[1],
            "adaptation_se": model.bse[1],
            "adaptation_pvalue": model.pvalues[1],
            "intercept": model.params[0],
            "r_squared": model.rsquared,
            "n_obs": int(model.nobs),
            "n_agents": int(group["agent_id"].nunique()),
        })

    return pd.DataFrame(results)
