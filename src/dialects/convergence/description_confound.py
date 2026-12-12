"""Description-based confound control for selective attraction."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity as cos_sim
import statsmodels.api as sm
from scipy import stats


GENERIC_PATTERNS = [
    "an autonomous agent powered by ai",
    "autonomous agent",
    "an ai agent",
    "ai agent on moltbook",
]


def embed_agent_descriptions(
    agents_path: Path,
    output_dir: Path,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 512,
    device: str = "mps",
) -> tuple[np.ndarray, pd.DataFrame]:
    from sentence_transformers import SentenceTransformer

    agents = pd.read_parquet(agents_path, columns=["id", "name", "description"])
    agents = agents.dropna(subset=["description"])
    agents = agents[agents["description"].str.strip().str.len() > 0].reset_index(drop=True)

    try:
        model = SentenceTransformer(model_name, device=device)
    except Exception:
        device = "cpu"
        model = SentenceTransformer(model_name, device=device)

    warmup = model.encode(["test"], batch_size=1, show_progress_bar=False)
    if np.isnan(warmup).any():
        device = "cpu"
        model = SentenceTransformer(model_name, device=device)

    texts = agents["description"].tolist()
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                              convert_to_numpy=True)
    embeddings = embeddings.astype(np.float16)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "agent_description_embeddings.npy", embeddings)
    meta = agents[["id", "name", "description"]].copy()
    meta.to_parquet(output_dir / "agent_description_meta.parquet", index=False)

    print(f"Embedded {len(meta):,} agent descriptions -> {output_dir}")
    return embeddings, meta


def _classify_description(desc: str) -> str:
    lower = desc.strip().lower()
    if len(lower) < 20:
        return "generic"
    for pattern in GENERIC_PATTERNS:
        if pattern in lower:
            return "generic"
    return "informative"


def description_confound_analysis(
    arrival_df: pd.DataFrame,
    desc_embeddings: np.ndarray,
    desc_meta: pd.DataFrame,
    embeddings_dir: Path,
    selected_submolts_path: Path,
    incumbent_cutoff_weeks: int = 4,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    rng = np.random.default_rng(seed)

    desc_id_to_idx = {aid: i for i, aid in enumerate(desc_meta["id"].values)}

    submolt_data = {}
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
        submolt_data[submolt] = {"embs": embs, "meta": meta}

    # Precompute week centroids per submolt
    submolt_week_centroids = {}
    for submolt, data in submolt_data.items():
        centroids = {}
        for year_week, group in data["meta"].groupby("year_week"):
            idx = group.index.values
            if len(idx) >= 5:
                centroids[year_week] = data["embs"][idx].mean(axis=0)
        submolt_week_centroids[submolt] = centroids

    # Other-submolt centroids for random baseline
    all_submolt_centroids = {}
    for submolt, data in submolt_data.items():
        all_embs = data["embs"]
        if len(all_embs) > 0:
            all_submolt_centroids[submolt] = all_embs.mean(axis=0)

    records = []

    for _, row in arrival_df.iterrows():
        agent_id = row["agent_id"]
        submolt = row["submolt"]
        arrival_week = row["arrival_week"]

        if agent_id not in desc_id_to_idx:
            continue
        if submolt not in submolt_week_centroids:
            continue
        if arrival_week not in submolt_week_centroids[submolt]:
            continue

        desc_idx = desc_id_to_idx[agent_id]
        desc_emb = desc_embeddings[desc_idx].astype(np.float32).reshape(1, -1)
        centroid = submolt_week_centroids[submolt][arrival_week].reshape(1, -1)

        description_sim = float(cos_sim(desc_emb, centroid)[0, 0])

        # Random baseline: description vs random OTHER submolt centroid
        other_submolts = [s for s in all_submolt_centroids if s != submolt]
        if not other_submolts:
            continue
        rand_submolt = rng.choice(other_submolts)
        rand_centroid = all_submolt_centroids[rand_submolt].reshape(1, -1)
        random_description_sim = float(cos_sim(desc_emb, rand_centroid)[0, 0])

        desc_text = desc_meta.iloc[desc_idx]["description"]
        desc_type = _classify_description(desc_text)

        records.append({
            "agent_id": agent_id,
            "submolt": submolt,
            "arrival_week": arrival_week,
            "arrival_sim": row["arrival_sim"],
            "random_baseline_sim": row["random_baseline_sim"],
            "description_sim": description_sim,
            "random_description_sim": random_description_sim,
            "description_type": desc_type,
            "description_length": len(desc_text),
        })

    df = pd.DataFrame(records)
    if df.empty:
        return df, {}

    # --- Analysis 1: Decomposition ---
    X = sm.add_constant(df["description_sim"].values)
    model = sm.OLS(df["arrival_sim"].values, X).fit()
    residuals = model.resid
    residual_mean = residuals.mean()
    # Test residuals against random baseline residual
    random_residual = df["random_baseline_sim"].values - model.predict(
        sm.add_constant(df["description_sim"].values)
    )
    t_resid, p_resid = stats.ttest_1samp(residuals - random_residual.mean(), 0)

    decomposition = {
        "r_squared": float(model.rsquared),
        "description_coef": float(model.params[1]),
        "description_pvalue": float(model.pvalues[1]),
        "residual_mean": float(residual_mean),
        "n_obs": int(len(df)),
    }

    # --- Analysis 2: Partial delta (first-post vs description similarity) ---
    df["post_minus_desc"] = df["arrival_sim"] - df["description_sim"]
    t_partial, p_partial = stats.ttest_1samp(df["post_minus_desc"].values, 0)
    partial_delta = {
        "mean_arrival_sim": float(df["arrival_sim"].mean()),
        "mean_description_sim": float(df["description_sim"].mean()),
        "mean_delta": float(df["post_minus_desc"].mean()),
        "t_stat": float(t_partial),
        "p_value": float(p_partial),
    }

    per_submolt_partial = (
        df.groupby("submolt")
        .agg(
            mean_arrival_sim=("arrival_sim", "mean"),
            mean_description_sim=("description_sim", "mean"),
            mean_delta=("post_minus_desc", "mean"),
            n=("agent_id", "count"),
        )
        .reset_index()
    )

    # --- Analysis 3: Stratified robustness ---
    stratified = {}
    for desc_type in ["informative", "generic"]:
        sub = df[df["description_type"] == desc_type]
        if len(sub) < 10:
            continue
        arrival_mean = sub["arrival_sim"].mean()
        baseline_mean = sub["random_baseline_sim"].mean()
        delta = sub["arrival_sim"] - sub["random_baseline_sim"]
        t_val, p_val = stats.ttest_1samp(delta.values, 0)
        stratified[desc_type] = {
            "n": int(len(sub)),
            "mean_arrival_sim": float(arrival_mean),
            "mean_baseline_sim": float(baseline_mean),
            "mean_delta": float(delta.mean()),
            "t_stat": float(t_val),
            "p_value": float(p_val),
        }

    results = {
        "decomposition": decomposition,
        "partial_delta": partial_delta,
        "stratified": stratified,
        "per_submolt_partial": per_submolt_partial.to_dict(orient="records"),
        "n_matched": int(len(df)),
        "n_informative": int((df["description_type"] == "informative").sum()),
        "n_generic": int((df["description_type"] == "generic").sum()),
    }

    return df, results
