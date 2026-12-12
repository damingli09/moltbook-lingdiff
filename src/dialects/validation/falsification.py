import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import statsmodels.api as sm


def f1_temporal_reversal(
    convergence_df: pd.DataFrame,
) -> pd.DataFrame:
    results = []

    for submolt, group in convergence_df.groupby("submolt"):
        group = group.sort_values("year_week").reset_index(drop=True)
        if len(group) < 4:
            continue

        # Reverse time
        t = np.arange(len(group))
        y_reversed = group["mean_similarity"].values[::-1]
        X = sm.add_constant(t)
        model = sm.OLS(y_reversed, X).fit(cov_type="HC3")

        results.append({
            "submolt": submolt,
            "reversed_slope": model.params[1],
            "reversed_pvalue": model.pvalues[1],
            "n_weeks": len(group),
        })

    return pd.DataFrame(results)


def f2_cross_submolt_mobility(
    embeddings_dir: Path,
    selected_submolts_path: Path,
) -> pd.DataFrame:
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    # Build per-agent per-submolt centroids
    agent_submolt_centroids = {}

    for submolt in submolts:
        sub_dir = Path(embeddings_dir) / submolt
        emb_path = sub_dir / "post_embeddings.npy"
        meta_path = sub_dir / "post_meta.parquet"

        if not emb_path.exists():
            continue

        embs = np.load(emb_path).astype(np.float32)
        meta = pd.read_parquet(meta_path)

        for agent_id, group in meta.groupby("agent_id"):
            idx = group.index.values
            centroid = embs[idx].mean(axis=0)
            agent_submolt_centroids.setdefault(agent_id, {})[submolt] = centroid

    # Find cross-posting agents (active in 2+ selected submolts)
    cross_agents = {
        agent: subs for agent, subs in agent_submolt_centroids.items()
        if len(subs) >= 2
    }
    print(f"Cross-posting agents: {len(cross_agents):,}")

    if not cross_agents:
        return pd.DataFrame()

    records = []
    for agent_id, sub_centroids in cross_agents.items():
        centroids = list(sub_centroids.values())
        submolt_names = list(sub_centroids.keys())

        # Compute all pairwise distances between the agent's per-submolt centroids
        all_centroids = np.array(centroids)
        if len(all_centroids) < 2:
            continue

        sim_matrix = cosine_similarity(all_centroids)
        triu = np.triu_indices(len(all_centroids), k=1)
        pairwise_sims = sim_matrix[triu]

        # Mean overall centroid
        overall = all_centroids.mean(axis=0)

        records.append({
            "agent_id": agent_id,
            "n_submolts": len(sub_centroids),
            "mean_pairwise_sim": float(pairwise_sims.mean()),
            "min_pairwise_sim": float(pairwise_sims.min()),
            "centroid_spread": float(1 - pairwise_sims.mean()),
        })

    df = pd.DataFrame(records)
    return df


def f3_karma_placebo(
    conformity_df: pd.DataFrame,
    posts_df: pd.DataFrame,
    n_shuffles: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    from dialects.convergence.karma import run_karma_conformity_regression

    rng = np.random.default_rng(seed)
    results = []

    for i in range(n_shuffles):
        shuffled_posts = posts_df.copy()
        # Shuffle scores within each submolt-week group
        for (submolt,), group in shuffled_posts.groupby(["submolt"]):
            idx = group.index
            shuffled_posts.loc[idx, "score"] = rng.permutation(
                shuffled_posts.loc[idx, "score"].values,
            )

        try:
            result, _ = run_karma_conformity_regression(conformity_df, shuffled_posts)
            results.append({
                "iteration": i,
                "shuffled_conformity_coef": result["conformity_coef"],
                "shuffled_conformity_pvalue": result["conformity_pvalue"],
            })
        except Exception:
            continue

    return pd.DataFrame(results)


def f4_topic_controlled_convergence(
    embeddings_dir: Path,
    selected_submolts_path: Path,
    n_topics: int = 5,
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

        # K-means clustering for topics
        km = KMeans(n_clusters=n_topics, random_state=seed, n_init=10)
        labels = km.fit_predict(embs)
        meta["topic"] = labels

        for topic in range(n_topics):
            topic_meta = meta[meta["topic"] == topic]
            if len(topic_meta) < 50:
                continue

            # Compute convergence within this topic
            convergence_records = []
            for year_week, group in topic_meta.groupby("year_week"):
                idx = group.index.values
                if len(idx) < min_posts:
                    continue
                if len(idx) > sample_size:
                    idx = rng.choice(idx, sample_size, replace=False)

                week_embs = embs[idx]
                sim_matrix = cosine_similarity(week_embs)
                triu_idx = np.triu_indices(len(week_embs), k=1)
                convergence_records.append({
                    "week_order": 0,
                    "sim": float(sim_matrix[triu_idx].mean()),
                })

            if len(convergence_records) < 4:
                continue

            df = pd.DataFrame(convergence_records).reset_index(drop=True)
            df["week_order"] = np.arange(len(df))
            t = df["week_order"].values
            y = df["sim"].values
            X = sm.add_constant(t)
            model = sm.OLS(y, X).fit(cov_type="HC3")

            results.append({
                "submolt": submolt,
                "topic": topic,
                "slope": model.params[1],
                "slope_pvalue": model.pvalues[1],
                "n_weeks": len(df),
                "n_posts": len(topic_meta),
            })

    return pd.DataFrame(results)


def f5_global_detrending(
    embeddings_dir: Path,
    selected_submolts_path: Path,
    sample_size: int = 1000,
    min_posts: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    rng = np.random.default_rng(seed)

    # Compute global mean embedding per week
    all_embs_by_week = {}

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
            all_embs_by_week.setdefault(year_week, []).append(embs[idx])

    global_means = {}
    for week, emb_list in all_embs_by_week.items():
        pooled = np.concatenate(emb_list, axis=0)
        global_means[week] = pooled.mean(axis=0)

    # Detrend and recompute convergence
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

        convergence_records = []
        for year_week, group in meta.groupby("year_week"):
            if year_week not in global_means:
                continue
            idx = group.index.values
            if len(idx) < min_posts:
                continue
            if len(idx) > sample_size:
                idx = rng.choice(idx, sample_size, replace=False)

            week_embs = embs[idx] - global_means[year_week]
            # Re-normalize
            norms = np.linalg.norm(week_embs, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-10)
            week_embs = week_embs / norms

            sim_matrix = cosine_similarity(week_embs)
            triu_idx = np.triu_indices(len(week_embs), k=1)
            convergence_records.append({
                "sim": float(sim_matrix[triu_idx].mean()),
            })

        if len(convergence_records) < 4:
            continue

        df = pd.DataFrame(convergence_records).reset_index(drop=True)
        t = np.arange(len(df))
        y = df["sim"].values
        X = sm.add_constant(t)
        model = sm.OLS(y, X).fit(cov_type="HC3")

        results.append({
            "submolt": submolt,
            "detrended_slope": model.params[1],
            "detrended_pvalue": model.pvalues[1],
            "n_weeks": len(df),
        })

    return pd.DataFrame(results)
