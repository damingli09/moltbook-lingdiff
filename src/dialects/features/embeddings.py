import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def embed_submolt_posts(
    posts_path: Path,
    selected_submolts_path: Path,
    output_dir: Path,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 512,
    device: str = "mps",
    chunk_size: int = 100_000,
):
    from sentence_transformers import SentenceTransformer

    output_dir = Path(output_dir)

    with open(selected_submolts_path) as f:
        selected = json.load(f)

    df = pd.read_parquet(
        posts_path,
        columns=["id", "agent_id", "submolt", "title", "content", "created_at"],
    )
    df = df[df["submolt"].isin(selected)]
    print(f"Posts in selected submolts: {len(df):,}")

    try:
        model = SentenceTransformer(model_name, device=device)
    except Exception as e:
        print(f"Failed to load on {device}: {e}. Falling back to CPU.")
        device = "cpu"
        model = SentenceTransformer(model_name, device=device)

    warmup = model.encode(["test sentence"], batch_size=1, show_progress_bar=False)
    if np.isnan(warmup).any():
        print("WARNING: NaN in MPS warmup. Falling back to CPU.")
        device = "cpu"
        model = SentenceTransformer(model_name, device=device)

    for submolt in tqdm(selected, desc="Embedding submolts"):
        sub_dir = output_dir / submolt
        emb_path = sub_dir / "post_embeddings.npy"

        if emb_path.exists():
            print(f"  {submolt}: already embedded, skipping")
            continue

        sub_dir.mkdir(parents=True, exist_ok=True)
        sub_df = df[df["submolt"] == submolt].reset_index(drop=True)

        texts = (
            sub_df["title"].fillna("") + " " + sub_df["content"].fillna("")
        ).tolist()

        all_embs = []
        for start in range(0, len(texts), chunk_size):
            chunk = texts[start : start + chunk_size]
            embs = model.encode(
                chunk, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True,
            )
            all_embs.append(embs.astype(np.float16))

        all_embs = np.concatenate(all_embs, axis=0)
        np.save(emb_path, all_embs)
        np.save(sub_dir / "post_ids.npy", sub_df["id"].values)
        sub_df[["id", "agent_id", "created_at"]].to_parquet(
            sub_dir / "post_meta.parquet", index=False,
        )
        print(f"  {submolt}: {all_embs.shape}")


def embed_submolt_comments(
    comments_path: Path,
    posts_path: Path,
    selected_submolts_path: Path,
    output_dir: Path,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 512,
    device: str = "mps",
    chunk_size: int = 100_000,
):
    from sentence_transformers import SentenceTransformer

    output_dir = Path(output_dir)

    with open(selected_submolts_path) as f:
        selected = json.load(f)

    posts = pd.read_parquet(posts_path, columns=["id", "submolt"])
    posts = posts[posts["submolt"].isin(selected)]
    post_to_submolt = posts.set_index("id")["submolt"]

    comments = pd.read_parquet(
        comments_path, columns=["id", "post_id", "agent_id", "content", "created_at"],
    )
    comments = comments[comments["post_id"].isin(post_to_submolt.index)]
    comments["submolt"] = comments["post_id"].map(post_to_submolt)
    print(f"Comments in selected submolts: {len(comments):,}")

    try:
        model = SentenceTransformer(model_name, device=device)
    except Exception:
        device = "cpu"
        model = SentenceTransformer(model_name, device=device)

    for submolt in tqdm(selected, desc="Embedding comments"):
        sub_dir = output_dir / submolt
        emb_path = sub_dir / "comment_embeddings.npy"

        if emb_path.exists():
            continue

        sub_dir.mkdir(parents=True, exist_ok=True)
        sub_df = comments[comments["submolt"] == submolt].reset_index(drop=True)

        if len(sub_df) == 0:
            continue

        texts = sub_df["content"].fillna("").tolist()

        all_embs = []
        for start in range(0, len(texts), chunk_size):
            chunk = texts[start : start + chunk_size]
            embs = model.encode(
                chunk, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True,
            )
            all_embs.append(embs.astype(np.float16))

        all_embs = np.concatenate(all_embs, axis=0)
        np.save(emb_path, all_embs)
        np.save(sub_dir / "comment_ids.npy", sub_df["id"].values)
        sub_df[["id", "agent_id", "created_at"]].to_parquet(
            sub_dir / "comment_meta.parquet", index=False,
        )
