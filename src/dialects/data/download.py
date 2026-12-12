"""Download Moltbook data from HuggingFace.

The source dataset stores each subset as one parquet file per daily dump under
``data/<subset>/<YYYY-MM-DD>.parquet``. This module downloads every daily file
for the requested subsets and concatenates them into a single parquet per
subset under ``output_dir/<subset>.parquet``.
"""
import re
from pathlib import Path

import pandas as pd


def _list_subset_files(repo_id: str, subset: str) -> list[str]:
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(repo_id)
    prefix = f"data/{subset}/"
    files = [
        f.rfilename
        for f in info.siblings
        if f.rfilename.startswith(prefix) and f.rfilename.endswith(".parquet")
    ]
    return sorted(files)


def download_subset(repo_id: str, subset: str, output_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{subset}.parquet"

    if out_path.exists():
        print(f"  {subset}: already downloaded -> {out_path}")
        return out_path

    files = _list_subset_files(repo_id, subset)
    if not files:
        raise FileNotFoundError(f"No parquet files found for subset '{subset}' in {repo_id}")

    print(f"  {subset}: {len(files)} daily files")
    frames = []
    for rfilename in files:
        local = hf_hub_download(repo_id, rfilename, repo_type="dataset")
        df = pd.read_parquet(local)
        if "dump_date" not in df.columns:
            m = re.search(r"(\d{4}-\d{2}-\d{2})", rfilename)
            if m:
                df["dump_date"] = m.group(1)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined.to_parquet(out_path, index=False)
    print(f"  {subset}: {len(combined):,} rows -> {out_path}")
    return out_path


def download_all(repo_id: str, subsets: list[str], output_dir: Path) -> dict[str, Path]:
    output_dir = Path(output_dir)
    print(f"Downloading {len(subsets)} subsets from {repo_id}")
    paths = {}
    for subset in subsets:
        paths[subset] = download_subset(repo_id, subset, output_dir)
    return paths
