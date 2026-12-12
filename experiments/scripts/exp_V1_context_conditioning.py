"""Experiment V1: Sorting vs. instantaneous context-conditioning.

Reviewer point: high arrival similarity could reflect LLMs conditioning on the
thread context they are replying into, not pre-existing compatibility. Two
tests using multi-submolt agents (agents active in >=2 selected submolts):

  V1a. Pre-arrival language predicts destination: for each agent's first post
       in submolt B, compare the agent's PRIOR posts (written in other submolts
       A, before joining B) to B's centroid vs. to centroids of random other
       submolts. Prior posts were generated in A's context, so they cannot be
       contaminated by B's thread context. If prior language predicts the
       chosen destination, sorting is real.

  V1b. First-post anchoring: is the agent's first post in B closer to the
       agent's own prior language (persona) or has it moved toward B's centroid
       relative to that prior language? Decompose:
         d_persona = cos(first_post_B, prior_centroid_A)
         d_community = cos(first_post_B, B_centroid)
       plus the counterfactual cos(prior_centroid_A, B_centroid). If
       d_community - cos(prior_A, B) is large, the first post shifted toward B
       beyond what the persona predicts -> evidence FOR context-conditioning.

Outputs in experiments/results/V1_context_conditioning/.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from exp_utils import (
    RESULTS, load_selected_submolts, load_submolt_embeddings, normalize_rows,
)

OUT = RESULTS / "V1_context_conditioning"
MIN_PRIOR_POSTS = 3
SEED = 42


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== Experiment V1: sorting vs. context-conditioning ===")
    submolts = load_selected_submolts()
    rng = np.random.default_rng(SEED)

    # Load all embeddings + metadata into one frame
    frames = []
    emb_store = {}
    for s in submolts:
        loaded = load_submolt_embeddings(s, "post")
        if loaded is None:
            continue
        embs, meta = loaded
        embs = normalize_rows(embs)
        meta = meta.dropna(subset=["agent_id"]).copy()
        meta["agent_id"] = meta["agent_id"].astype(str)
        meta["submolt"] = s
        meta["emb_row"] = meta.index.values
        emb_store[s] = embs
        frames.append(meta[["agent_id", "submolt", "created_at", "year_week", "emb_row"]])
    if not frames:
        raise SystemExit(
            "No per-submolt post embeddings found under data/embeddings/. "
            "Experiment V1 requires the external post-embedding bundle; see the top-level "
            "README ('External data') for the download link, then place the per-submolt "
            "post_embeddings.npy / post_meta.parquet files under data/embeddings/<submolt>/."
        )
    allmeta = pd.concat(frames, ignore_index=True)

    # Weekly centroids per submolt
    centroids = {}
    for s, g in allmeta[allmeta["submolt"].notna()].groupby("submolt"):
        for w, gw in g.groupby("year_week"):
            if len(gw) >= 5:
                c = emb_store[s][gw["emb_row"].values].mean(axis=0)
                centroids[(s, w)] = c / np.linalg.norm(c)

    # Multi-submolt agents: first post time per (agent, submolt)
    firsts = (
        allmeta.sort_values("created_at")
        .groupby(["agent_id", "submolt"])
        .first()
        .reset_index()
    )
    multi = firsts.groupby("agent_id").size()
    multi_agents = set(multi[multi >= 2].index)
    print(f"Agents active in >=2 selected submolts: {len(multi_agents):,}")

    records = []
    for agent in multi_agents:
        af = firsts[firsts["agent_id"] == agent].sort_values("created_at")
        agent_posts = allmeta[allmeta["agent_id"] == agent].sort_values("created_at")

        # every submolt B the agent joins after having posted elsewhere
        for i in range(1, len(af)):
            row = af.iloc[i]
            B, tB, wB = row["submolt"], row["created_at"], row["year_week"]

            prior = agent_posts[
                (agent_posts["created_at"] < tB) & (agent_posts["submolt"] != B)
            ]
            if len(prior) < MIN_PRIOR_POSTS:
                continue

            cB = centroids.get((B, wB))
            if cB is None:
                continue

            prior_embs = np.stack([
                emb_store[p["submolt"]][p["emb_row"]] for _, p in prior.iterrows()
            ])
            prior_centroid = prior_embs.mean(axis=0)
            prior_centroid = prior_centroid / np.linalg.norm(prior_centroid)

            # random alternative submolts with a centroid in the same week
            alt = [s for s in submolts if s != B and (s, wB) in centroids]
            if len(alt) < 5:
                continue
            alt_sample = rng.choice(alt, size=min(10, len(alt)), replace=False)
            sim_prior_alt = float(np.mean([
                prior_centroid @ centroids[(s, wB)] for s in alt_sample
            ]))

            first_emb = emb_store[B][row["emb_row"]]

            records.append({
                "agent_id": agent,
                "dest_submolt": B,
                "year_week": wB,
                "n_prior_posts": len(prior),
                # V1a: prior language vs destination
                "sim_prior_dest": float(prior_centroid @ cB),
                "sim_prior_alt": sim_prior_alt,
                # V1b: first-post anchoring decomposition
                "sim_first_prior": float(first_emb @ prior_centroid),
                "sim_first_dest": float(first_emb @ cB),
            })

    df = pd.DataFrame(records)
    df.to_parquet(OUT / "multi_submolt_arrivals.parquet", index=False)
    print(f"{len(df):,} agent-arrival events with >= {MIN_PRIOR_POSTS} prior posts")

    # V1a: paired t-test — prior language closer to destination than alternatives?
    t_a, p_a = stats.ttest_rel(df["sim_prior_dest"], df["sim_prior_alt"])
    delta_a = float((df["sim_prior_dest"] - df["sim_prior_alt"]).mean())

    # V1b: does the first post move toward B beyond what prior language predicts?
    # shift = sim(first, B) - sim(prior_centroid, B): positive => contextual pull
    df["context_shift"] = df["sim_first_dest"] - df["sim_prior_dest"]
    t_b, p_b = stats.ttest_1samp(df["context_shift"], 0)
    # and is the first post still anchored to the persona?
    anchored = float((df["sim_first_prior"] > df["sim_first_dest"]).mean())

    summary = {
        "n_events": len(df),
        "n_agents": int(df["agent_id"].nunique()),
        "V1a_prior_predicts_destination": {
            "mean_sim_prior_dest": float(df["sim_prior_dest"].mean()),
            "mean_sim_prior_alt": float(df["sim_prior_alt"].mean()),
            "delta": delta_a,
            "t": float(t_a),
            "p": float(p_a),
        },
        "V1b_first_post_anchoring": {
            "mean_sim_first_prior_persona": float(df["sim_first_prior"].mean()),
            "mean_sim_first_dest": float(df["sim_first_dest"].mean()),
            "mean_context_shift": float(df["context_shift"].mean()),
            "t": float(t_b),
            "p": float(p_b),
            "frac_first_post_closer_to_persona_than_dest": anchored,
        },
    }
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nV1a: prior->dest {summary['V1a_prior_predicts_destination']['mean_sim_prior_dest']:.3f} "
          f"vs prior->alt {summary['V1a_prior_predicts_destination']['mean_sim_prior_alt']:.3f} "
          f"(delta={delta_a:.3f}, t={t_a:.1f}, p={p_a:.2g})")
    print(f"V1b: context shift = {summary['V1b_first_post_anchoring']['mean_context_shift']:.4f} "
          f"(t={t_b:.1f}, p={p_b:.2g}); "
          f"{anchored:.1%} of first posts closer to persona than to destination centroid")


if __name__ == "__main__":
    main()
