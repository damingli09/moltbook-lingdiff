"""Cohort analysis: newcomer/incumbent decomposition, arrival similarity, karma selection."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity as cos_sim


def _add_year_week(meta: pd.DataFrame) -> pd.DataFrame:
    meta = meta.copy()
    meta["week"] = meta["created_at"].dt.isocalendar().week.astype(int)
    meta["year_week"] = (
        meta["created_at"].dt.isocalendar().year.astype(str)
        + "-W"
        + meta["week"].astype(str).str.zfill(2)
    )
    return meta


def newcomer_incumbent_decomposition(
    embeddings_dir: Path,
    selected_submolts_path: Path,
    incumbent_cutoff_weeks: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """For each submolt+week, compute similarities among incumbents, newcomers, and cross-group.

    Incumbents = agents whose first post falls in the first ``incumbent_cutoff_weeks`` weeks.
    Newcomers  = agents whose first post falls after that cutoff.
    """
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
        meta = _add_year_week(meta)
        meta = meta.dropna(subset=["agent_id"])

        weeks_sorted = sorted(meta["year_week"].unique())
        if len(weeks_sorted) < incumbent_cutoff_weeks + 2:
            continue

        cutoff_weeks = set(weeks_sorted[:incumbent_cutoff_weeks])

        # Determine each agent's first week
        agent_first_week = (
            meta.groupby("agent_id")["year_week"].min().reset_index(name="first_week")
        )
        incumbents = set(
            agent_first_week[agent_first_week["first_week"].isin(cutoff_weeks)]["agent_id"]
        )
        newcomers = set(agent_first_week["agent_id"]) - incumbents

        for year_week, group in meta.groupby("year_week"):
            inc_mask = group["agent_id"].isin(incumbents)
            new_mask = group["agent_id"].isin(newcomers)

            inc_idx = group.index.values[inc_mask.values]
            new_idx = group.index.values[new_mask.values]

            rec = {
                "submolt": submolt,
                "year_week": year_week,
                "n_incumbent_posts": len(inc_idx),
                "n_newcomer_posts": len(new_idx),
                "incumbent_sim": np.nan,
                "newcomer_sim": np.nan,
                "cross_sim": np.nan,
            }

            # Incumbent-only similarity
            if len(inc_idx) >= 5:
                sample = inc_idx
                if len(sample) > 500:
                    sample = rng.choice(sample, 500, replace=False)
                inc_embs = embs[sample]
                sim = cos_sim(inc_embs)
                triu = np.triu_indices(len(inc_embs), k=1)
                rec["incumbent_sim"] = float(sim[triu].mean())

            # Newcomer-only similarity
            if len(new_idx) >= 5:
                sample = new_idx
                if len(sample) > 500:
                    sample = rng.choice(sample, 500, replace=False)
                new_embs = embs[sample]
                sim = cos_sim(new_embs)
                triu = np.triu_indices(len(new_embs), k=1)
                rec["newcomer_sim"] = float(sim[triu].mean())

            # Cross-group similarity
            if len(inc_idx) >= 3 and len(new_idx) >= 3:
                inc_sample = inc_idx if len(inc_idx) <= 300 else rng.choice(inc_idx, 300, replace=False)
                new_sample = new_idx if len(new_idx) <= 300 else rng.choice(new_idx, 300, replace=False)
                cross = cos_sim(embs[inc_sample], embs[new_sample])
                rec["cross_sim"] = float(cross.mean())

            records.append(rec)

    df = pd.DataFrame(records)
    df = df.sort_values(["submolt", "year_week"]).reset_index(drop=True)
    return df


def arrival_similarity(
    embeddings_dir: Path,
    selected_submolts_path: Path,
    incumbent_cutoff_weeks: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """Measure how similar each newcomer's first post is to the submolt centroid at arrival.

    For each newcomer (first post after week ``incumbent_cutoff_weeks``):
      - similarity of their first-post embedding to the community centroid at that week
      - random baseline: similarity of a randomly-chosen post from *another* submolt
    """
    with open(selected_submolts_path) as f:
        submolts = json.load(f)

    rng = np.random.default_rng(seed)

    # Pre-load all embeddings and metadata
    submolt_data = {}
    for submolt in submolts:
        sub_dir = Path(embeddings_dir) / submolt
        emb_path = sub_dir / "post_embeddings.npy"
        meta_path = sub_dir / "post_meta.parquet"
        if not emb_path.exists():
            continue
        embs = np.load(emb_path).astype(np.float32)
        meta = pd.read_parquet(meta_path)
        meta = _add_year_week(meta)
        meta = meta.dropna(subset=["agent_id"])
        submolt_data[submolt] = {"embs": embs, "meta": meta}

    records = []

    for submolt, data in submolt_data.items():
        embs = data["embs"]
        meta = data["meta"]

        weeks_sorted = sorted(meta["year_week"].unique())
        if len(weeks_sorted) < incumbent_cutoff_weeks + 2:
            continue

        cutoff_weeks = set(weeks_sorted[:incumbent_cutoff_weeks])

        # Determine each agent's first post (keep original integer index for embedding lookup)
        meta_sorted = meta.sort_values("created_at")
        first_post_rows = meta_sorted.groupby("agent_id").head(1)
        # Store the original df index as a column so we can look up embeddings
        first_post_rows = first_post_rows.copy()
        first_post_rows["_emb_idx"] = first_post_rows.index
        first_post_idx = first_post_rows.set_index("agent_id")

        # Compute submolt centroid per week (using all posts in that week)
        week_centroids = {}
        for year_week, group in meta.groupby("year_week"):
            idx = group.index.values
            if len(idx) >= 5:
                week_centroids[year_week] = embs[idx].mean(axis=0)

        # Other-submolt embeddings pool for random baseline
        other_embs_list = []
        for other_submolt, other_data in submolt_data.items():
            if other_submolt == submolt:
                continue
            other_embs_list.append(other_data["embs"])
        if not other_embs_list:
            continue
        other_pool = np.concatenate(other_embs_list, axis=0)

        # For each newcomer agent
        for agent_id, row in first_post_idx.iterrows():
            if row["year_week"] in cutoff_weeks:
                continue  # incumbent, skip

            arrival_week = row["year_week"]
            if arrival_week not in week_centroids:
                continue

            centroid = week_centroids[arrival_week].reshape(1, -1)
            emb_idx = int(row["_emb_idx"])
            first_emb = embs[emb_idx].reshape(1, -1)
            arrival_sim = float(cos_sim(first_emb, centroid)[0, 0])

            # Random baseline: sample a post from other submolts
            rand_idx = rng.integers(0, len(other_pool))
            rand_emb = other_pool[rand_idx].reshape(1, -1)
            random_sim = float(cos_sim(rand_emb, centroid)[0, 0])

            records.append({
                "submolt": submolt,
                "agent_id": agent_id,
                "arrival_week": arrival_week,
                "arrival_sim": arrival_sim,
                "random_baseline_sim": random_sim,
                "delta": arrival_sim - random_sim,
            })

    return pd.DataFrame(records)


def karma_selection_pressure(
    embeddings_dir: Path,
    selected_submolts_path: Path,
    posts_df: pd.DataFrame,
    min_agent_posts: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Test whether conforming agents have higher posting rates and retention.

    For each submolt, split agents by median conformity (cosine similarity
    of their posts to the submolt centroid). Track posting frequency and
    retention (weeks active after first post) for each group.

    Only considers agents with at least ``min_agent_posts`` posts so the
    conformity estimate and retention metrics are meaningful.
    """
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
        meta = _add_year_week(meta)
        meta = meta.dropna(subset=["agent_id"])

        # Merge karma scores
        posts_sub = posts_df[posts_df["submolt"] == submolt][["id", "score"]].dropna(subset=["score"])
        meta_merged = meta.merge(posts_sub, on="id", how="left")

        # Compute per-post conformity (similarity to weekly centroid)
        weeks_sorted = sorted(meta["year_week"].unique())
        if len(weeks_sorted) < 6:
            continue

        # Build centroid per week
        week_centroids = {}
        for year_week, group in meta.groupby("year_week"):
            idx = group.index.values
            if len(idx) >= 5:
                week_centroids[year_week] = embs[idx].mean(axis=0)

        # Compute conformity per post (vectorized per week)
        meta_merged["conformity"] = np.nan
        for year_week, group in meta_merged.groupby("year_week"):
            if year_week not in week_centroids:
                continue
            idx = group.index.values
            week_embs = embs[idx]
            centroid = week_centroids[year_week].reshape(1, -1)
            sims = cos_sim(week_embs, centroid).ravel()
            meta_merged.loc[idx, "conformity"] = sims
        meta_merged = meta_merged.dropna(subset=["conformity"])

        # Filter to agents with enough posts for stable conformity estimate
        agent_post_counts = meta_merged.groupby("agent_id").size()
        eligible_agents = agent_post_counts[agent_post_counts >= min_agent_posts].index
        meta_merged = meta_merged[meta_merged["agent_id"].isin(eligible_agents)]
        if len(meta_merged) < 20:
            continue

        # Agent-level median conformity
        agent_conformity = meta_merged.groupby("agent_id")["conformity"].mean()
        median_conf = agent_conformity.median()

        conforming_agents = set(agent_conformity[agent_conformity >= median_conf].index)
        nonconforming_agents = set(agent_conformity[agent_conformity < median_conf].index)

        # Agent first and last week
        agent_weeks = meta_merged.groupby("agent_id")["year_week"].agg(["min", "max", "nunique", "count"])
        agent_weeks.columns = ["first_week", "last_week", "n_weeks_active", "n_posts"]

        # Convert first_week to an ordinal for tenure-relative analysis
        week_to_idx = {w: i for i, w in enumerate(weeks_sorted)}
        agent_weeks["first_week_idx"] = agent_weeks["first_week"].map(week_to_idx)
        agent_weeks["last_week_idx"] = agent_weeks["last_week"].map(week_to_idx)
        agent_weeks["tenure_weeks"] = agent_weeks["last_week_idx"] - agent_weeks["first_week_idx"] + 1

        # Posts per active week
        agent_weeks["posts_per_week"] = agent_weeks["n_posts"] / agent_weeks["n_weeks_active"].clip(lower=1)

        for agent_id, aw in agent_weeks.iterrows():
            group_label = "conforming" if agent_id in conforming_agents else "nonconforming"
            records.append({
                "submolt": submolt,
                "agent_id": agent_id,
                "group": group_label,
                "mean_conformity": float(agent_conformity.get(agent_id, np.nan)),
                "n_posts": int(aw["n_posts"]),
                "n_weeks_active": int(aw["n_weeks_active"]),
                "tenure_weeks": int(aw["tenure_weeks"]),
                "posts_per_week": float(aw["posts_per_week"]),
                "first_week_idx": int(aw["first_week_idx"]),
            })

    return pd.DataFrame(records)
