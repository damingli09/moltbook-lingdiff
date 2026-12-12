import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_ci(
    data: np.ndarray,
    statistic_fn=np.mean,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    boot_stats = []

    for _ in range(n_bootstrap):
        sample = rng.choice(data, size=len(data), replace=True)
        boot_stats.append(statistic_fn(sample))

    boot_stats = np.array(boot_stats)
    alpha = 1 - ci
    lower = np.percentile(boot_stats, 100 * alpha / 2)
    upper = np.percentile(boot_stats, 100 * (1 - alpha / 2))

    return {
        "estimate": float(statistic_fn(data)),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "se": float(boot_stats.std()),
    }


def compute_effect_sizes(
    local_slopes: np.ndarray,
    global_slope: float,
) -> dict:
    diffs = local_slopes - global_slope
    pooled_std = local_slopes.std()

    cohens_d = diffs.mean() / pooled_std if pooled_std > 0 else 0.0

    return {
        "cohens_d": float(cohens_d),
        "mean_diff": float(diffs.mean()),
        "pooled_std": float(pooled_std),
        "fraction_positive": float((diffs > 0).mean()),
    }
