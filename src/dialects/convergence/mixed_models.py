"""Mixed-effects model upgrades for karma-conformity and post-level convergence."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity as cos_sim
import statsmodels.api as sm
from statsmodels.regression.mixed_linear_model import MixedLM


def run_karma_conformity_mixed(
    conformity_df: pd.DataFrame,
    posts_df: pd.DataFrame,
    min_agent_posts: int = 5,
) -> tuple[dict, object]:
    """Mixed-effects karma-conformity regression:
    log(1+score) ~ conformity + controls + submolt_FE + (1 | agent_id)

    Replaces the OLS version in karma.py with proper random intercepts
    for agents, accounting for post-level nesting within agents.
    """
    merged = conformity_df.merge(
        posts_df[["id", "score", "content_length", "token_count", "created_at", "submolt"]],
        left_on="post_id",
        right_on="id",
        how="inner",
        suffixes=("", "_post"),
    )

    # Compute controls (same as karma.py)
    first_post = merged.groupby(["submolt", "agent_id"])["created_at"].min().reset_index(
        name="first_post_at",
    )
    merged = merged.merge(first_post, on=["submolt", "agent_id"], how="left")
    merged["agent_tenure_days"] = (
        merged["created_at"] - merged["first_post_at"]
    ).dt.total_seconds() / 86400
    merged["log_agent_tenure"] = np.log1p(merged["agent_tenure_days"])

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
    merged = merged.dropna(subset=["score"])
    merged["log_score"] = np.log1p(merged["score"].clip(lower=0))

    print(f"Mixed-effects sample: {len(merged):,} posts from "
          f"{merged['agent_id'].nunique():,} agents in "
          f"{merged['submolt'].nunique()} submolts")

    # Build design matrix
    y = merged["log_score"].values
    X_vars = merged[["conformity", "log_submolt_size", "log_agent_tenure", "log_post_length"]].copy()

    # Week fixed effects
    week_dummies = pd.get_dummies(merged["year_week"], prefix="wk", drop_first=True, dtype=float)
    # Submolt fixed effects
    submolt_dummies = pd.get_dummies(merged["submolt"], prefix="sm", drop_first=True, dtype=float)

    X = pd.concat([X_vars, week_dummies, submolt_dummies], axis=1)
    X = sm.add_constant(X)

    groups = merged["agent_id"].values

    model = MixedLM(y, X, groups=groups)
    result = model.fit(reml=True)

    output = {
        "conformity_coef": float(result.fe_params["conformity"]),
        "conformity_se": float(result.bse_fe["conformity"]),
        "conformity_pvalue": float(result.pvalues["conformity"]),
        "conformity_ci_lower": float(result.conf_int().loc["conformity", 0]),
        "conformity_ci_upper": float(result.conf_int().loc["conformity", 1]),
        "log_submolt_size_coef": float(result.fe_params["log_submolt_size"]),
        "log_agent_tenure_coef": float(result.fe_params["log_agent_tenure"]),
        "log_post_length_coef": float(result.fe_params["log_post_length"]),
        "agent_re_var": float(result.cov_re.iloc[0, 0]),
        "residual_var": float(result.scale),
        "n_obs": int(result.nobs),
        "n_agents": int(merged["agent_id"].nunique()),
        "n_submolts": int(merged["submolt"].nunique()),
        "log_likelihood": float(result.llf),
        "aic": float(result.aic),
        "bic": float(result.bic),
    }

    return output, result


def run_convergence_mixed_per_submolt(
    embeddings_dir: Path,
    selected_submolts_path: Path,
    min_agent_posts: int = 3,
) -> pd.DataFrame:
    """Post-level convergence with mixed-effects model per submolt:
    similarity_to_centroid ~ week + (1 | agent_id)

    Instead of aggregating to submolt-week level (as in semantic.py),
    this operates at the post level with random intercepts for agents.
    """
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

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
        meta = meta.dropna(subset=["agent_id"])

        # Filter to agents with enough posts
        agent_counts = meta.groupby("agent_id").size()
        eligible = agent_counts[agent_counts >= min_agent_posts].index
        meta_elig = meta[meta["agent_id"].isin(eligible)]

        if len(meta_elig) < 50 or meta_elig["agent_id"].nunique() < 10:
            continue

        # Compute week centroids (from ALL posts)
        weeks_sorted = sorted(meta["year_week"].unique())
        week_to_idx = {w: i for i, w in enumerate(weeks_sorted)}

        week_centroids = {}
        for year_week, group in meta.groupby("year_week"):
            idx = group.index.values
            if len(idx) >= 5:
                week_centroids[year_week] = embs[idx].mean(axis=0)

        # Compute per-post similarity to centroid
        sims = []
        time_indices = []
        agent_ids = []

        for _, row in meta_elig.iterrows():
            year_week = row["year_week"]
            if year_week not in week_centroids:
                continue
            post_emb = embs[row.name].reshape(1, -1)
            centroid = week_centroids[year_week].reshape(1, -1)
            sim = float(cos_sim(post_emb, centroid)[0, 0])
            sims.append(sim)
            time_indices.append(week_to_idx[year_week])
            agent_ids.append(str(row["agent_id"]))

        if len(sims) < 50:
            continue

        # Fit mixed-effects model
        df_model = pd.DataFrame({
            "similarity": sims,
            "time_index": time_indices,
            "agent_id": agent_ids,
        })

        X = sm.add_constant(df_model[["time_index"]])
        y = df_model["similarity"].values
        groups = df_model["agent_id"].values

        try:
            model = MixedLM(y, X, groups=groups)
            fit = model.fit(reml=True)

            results.append({
                "submolt": submolt,
                "slope_mixed": float(fit.fe_params["time_index"]),
                "slope_se_mixed": float(fit.bse_fe["time_index"]),
                "slope_pvalue_mixed": float(fit.pvalues["time_index"]),
                "intercept_mixed": float(fit.fe_params["const"]),
                "agent_re_var": float(fit.cov_re.iloc[0, 0]),
                "residual_var": float(fit.scale),
                "n_obs": int(fit.nobs),
                "n_agents": int(df_model["agent_id"].nunique()),
                "aic": float(fit.aic),
            })
        except Exception as e:
            print(f"  {submolt}: mixed model failed ({e})")
            continue

    return pd.DataFrame(results)
