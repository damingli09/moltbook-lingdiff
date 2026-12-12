"""Size-moderation analysis: does submolt size predict convergence slope?"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import statsmodels.api as sm


def _run_ols(y: np.ndarray, X: np.ndarray, predictor_name: str) -> dict:
    """Run OLS with HC3 errors and return summary dict."""
    X_const = sm.add_constant(X)
    model = sm.OLS(y, X_const).fit(cov_type="HC3")
    return {
        "predictor": predictor_name,
        "coef": float(model.params[1]),
        "se": float(model.bse[1]),
        "pvalue": float(model.pvalues[1]),
        "r_squared": float(model.rsquared),
        "r_squared_adj": float(model.rsquared_adj),
        "n": int(model.nobs),
        "intercept": float(model.params[0]),
    }


def size_moderation_analysis(
    trends_df: pd.DataFrame,
    descriptors_df: pd.DataFrame,
) -> dict:
    """
    Test whether convergence slope correlates with submolt structural features.

    Parameters
    ----------
    trends_df : pd.DataFrame
        Convergence slopes per submolt (from convergence_slopes.parquet).
    descriptors_df : pd.DataFrame
        Submolt descriptors (from selected_submolt_descriptors.parquet).

    Returns
    -------
    dict with keys: univariate_models (list of dicts), combined_model (dict),
    merged_data (DataFrame as records).
    """
    merged = trends_df.merge(descriptors_df, on="submolt", how="inner")
    merged["log_n_agents"] = np.log(merged["n_agents"])

    y = merged["slope"].values
    predictors = {
        "log_n_agents": merged["log_n_agents"].values,
        "posts_per_agent": merged["posts_per_agent"].values,
        "comments_per_post": merged["comments_per_post"].values,
        "agent_turnover_frac": merged["agent_turnover_frac"].values,
    }

    # Univariate models
    univariate_results = []
    for name, x in predictors.items():
        result = _run_ols(y, x, name)
        univariate_results.append(result)

    # Combined model
    X_all = np.column_stack(list(predictors.values()))
    X_all_const = sm.add_constant(X_all)
    combined = sm.OLS(y, X_all_const).fit(cov_type="HC3")

    pred_names = list(predictors.keys())
    combined_result = {
        "predictors": pred_names,
        "coefs": {pred_names[i]: float(combined.params[i + 1]) for i in range(len(pred_names))},
        "pvalues": {pred_names[i]: float(combined.pvalues[i + 1]) for i in range(len(pred_names))},
        "ses": {pred_names[i]: float(combined.bse[i + 1]) for i in range(len(pred_names))},
        "r_squared": float(combined.rsquared),
        "r_squared_adj": float(combined.rsquared_adj),
        "f_pvalue": float(combined.f_pvalue),
        "n": int(combined.nobs),
        "intercept": float(combined.params[0]),
    }

    return {
        "univariate_models": univariate_results,
        "combined_model": combined_result,
        "merged_data": merged.to_dict(orient="records"),
    }


def compute_specialization_index(
    embeddings_dir: Path,
    submolts: list[str],
) -> pd.DataFrame:
    """
    Compute a specialization index per submolt: the mean cosine distance
    of a submolt's embedding centroid from the global centroid.

    Higher values indicate more niche/specialized submolts.

    Parameters
    ----------
    embeddings_dir : Path
        Directory containing per-submolt embedding subdirectories.
    submolts : list[str]
        List of submolt names.

    Returns
    -------
    pd.DataFrame with columns: submolt, specialization_index
    """
    centroids = {}
    all_embs = []

    for submolt in submolts:
        emb_path = Path(embeddings_dir) / submolt / "post_embeddings.npy"
        if not emb_path.exists():
            continue
        embs = np.load(emb_path).astype(np.float32)
        centroids[submolt] = embs.mean(axis=0)
        all_embs.append(embs)

    if not all_embs:
        return pd.DataFrame(columns=["submolt", "specialization_index"])

    global_centroid = np.concatenate(all_embs, axis=0).mean(axis=0, keepdims=True)

    records = []
    for submolt, centroid in centroids.items():
        cos_sim = cosine_similarity(centroid.reshape(1, -1), global_centroid)[0, 0]
        records.append({
            "submolt": submolt,
            "specialization_index": float(1.0 - cos_sim),
        })

    return pd.DataFrame(records).sort_values("specialization_index", ascending=False).reset_index(drop=True)
