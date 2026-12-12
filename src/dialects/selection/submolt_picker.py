import json
import numpy as np
import pandas as pd
from pathlib import Path


def compute_submolt_descriptors(
    posts_df: pd.DataFrame,
    comments_df: pd.DataFrame,
) -> pd.DataFrame:
    posts_df = posts_df.copy()
    posts_df["week"] = posts_df["created_at"].dt.isocalendar().week.astype(int)

    post_stats = posts_df.groupby("submolt").agg(
        n_posts=("id", "count"),
        n_agents=("agent_id", "nunique"),
        n_active_weeks=("week", "nunique"),
    ).reset_index()

    post_stats["posts_per_agent"] = post_stats["n_posts"] / post_stats["n_agents"]

    comment_counts = comments_df.groupby("post_id").size().reset_index(name="n_comments")
    posts_with_comments = posts_df[["id", "submolt"]].merge(
        comment_counts, left_on="id", right_on="post_id", how="left",
    )
    posts_with_comments["n_comments"] = posts_with_comments["n_comments"].fillna(0)
    comment_ratio = posts_with_comments.groupby("submolt")["n_comments"].mean().reset_index(
        name="comments_per_post",
    )
    post_stats = post_stats.merge(comment_ratio, on="submolt", how="left")

    midpoint = posts_df["created_at"].quantile(0.5)
    first_post = posts_df.groupby(["submolt", "agent_id"])["created_at"].min().reset_index(
        name="first_post_at",
    )
    turnover = first_post.groupby("submolt").apply(
        lambda g: (g["first_post_at"] > midpoint).mean(),
        include_groups=False,
    ).reset_index(name="agent_turnover_frac")

    post_stats = post_stats.merge(turnover, on="submolt", how="left")
    return post_stats


def assign_size_tier(n_agents: int, tiers: dict) -> str | None:
    for tier_name, (lo, hi) in tiers.items():
        if lo <= n_agents < hi:
            return tier_name
    return None


def select_submolts(
    descriptors: pd.DataFrame,
    min_unique_agents: int = 50,
    min_total_posts: int = 500,
    min_active_weeks: int = 8,
    min_comments_per_post: float = 0.5,
    n_per_size_tier: int = 5,
    size_tiers: dict | None = None,
    exclude_submolts: list[str] | None = None,
    seed: int = 42,
) -> list[str]:
    if size_tiers is None:
        size_tiers = {"small": [50, 200], "medium": [200, 1000], "large": [1000, 999999]}

    eligible = descriptors[
        (descriptors["n_agents"] >= min_unique_agents)
        & (descriptors["n_posts"] >= min_total_posts)
        & (descriptors["n_active_weeks"] >= min_active_weeks)
        & (descriptors["comments_per_post"] >= min_comments_per_post)
    ].copy()

    if exclude_submolts:
        excluded = eligible[eligible["submolt"].isin(exclude_submolts)]
        if not excluded.empty:
            print(f"Excluding submolts: {excluded['submolt'].tolist()}")
        eligible = eligible[~eligible["submolt"].isin(exclude_submolts)]

    print(f"Eligible submolts: {len(eligible):,} (from {len(descriptors):,})")

    eligible["size_tier"] = eligible["n_agents"].apply(
        lambda x: assign_size_tier(x, size_tiers),
    )
    eligible = eligible.dropna(subset=["size_tier"])

    rng = np.random.default_rng(seed)
    selected = []

    for tier_name in size_tiers:
        tier_pool = eligible[eligible["size_tier"] == tier_name].copy()
        print(f"  {tier_name}: {len(tier_pool)} eligible")
        if len(tier_pool) == 0:
            continue

        # Stratify within tier by activity and turnover diversity
        tier_pool = tier_pool.sort_values(
            ["posts_per_agent", "agent_turnover_frac"],
            ascending=[False, True],
        )

        n_pick = min(n_per_size_tier, len(tier_pool))
        if len(tier_pool) <= n_pick:
            selected.extend(tier_pool["submolt"].tolist())
        else:
            indices = np.linspace(0, len(tier_pool) - 1, n_pick, dtype=int)
            selected.extend(tier_pool.iloc[indices]["submolt"].tolist())

    print(f"Selected {len(selected)} submolts")
    return selected


def run_selection(
    posts_df: pd.DataFrame,
    comments_df: pd.DataFrame,
    cfg: dict,
    output_dir: Path,
) -> list[str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    descriptors = compute_submolt_descriptors(posts_df, comments_df)
    desc_path = output_dir / "submolt_descriptors.parquet"
    descriptors.to_parquet(desc_path, index=False)
    print(f"Descriptors: {len(descriptors):,} submolts -> {desc_path}")

    size_tiers = {k: v for k, v in cfg.get("size_tiers", {}).items()}
    selected = select_submolts(
        descriptors,
        min_unique_agents=cfg["min_unique_agents"],
        min_total_posts=cfg["min_total_posts"],
        min_active_weeks=cfg["min_active_weeks"],
        min_comments_per_post=cfg["min_comments_per_post"],
        n_per_size_tier=cfg["n_per_size_tier"],
        size_tiers=size_tiers,
        exclude_submolts=cfg.get("exclude_submolts"),
        seed=cfg["seed"],
    )

    out_path = output_dir / "selected_submolts.json"
    with open(out_path, "w") as f:
        json.dump(selected, f, indent=2)
    print(f"Selected submolts -> {out_path}")

    summary = descriptors[descriptors["submolt"].isin(selected)].copy()
    summary.to_parquet(output_dir / "selected_submolt_descriptors.parquet", index=False)

    return selected
