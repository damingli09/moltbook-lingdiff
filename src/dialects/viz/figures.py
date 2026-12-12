import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from pathlib import Path
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def set_style():
    sns.set_theme(style="whitegrid", font_scale=1.3)
    plt.rcParams.update({
        "figure.figsize": (8, 5),
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
    })


def fig1_submolt_selection(
    descriptors: pd.DataFrame,
    selected: list[str],
    output_path: Path,
):
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    desc = descriptors.copy()
    desc["selected"] = desc["submolt"].isin(selected)

    ax1.scatter(
        desc[~desc["selected"]]["n_agents"],
        desc[~desc["selected"]]["posts_per_agent"],
        alpha=0.2, s=10, color="gray", label="Other",
    )
    ax1.scatter(
        desc[desc["selected"]]["n_agents"],
        desc[desc["selected"]]["posts_per_agent"],
        alpha=0.8, s=40, color="tab:blue", label="Selected",
        edgecolors="black", linewidths=0.5,
    )
    ax1.set_xlabel("Unique Agents")
    ax1.set_ylabel("Posts per Agent")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.legend()
    ax1.set_title("Submolt Selection")

    sel_desc = desc[desc["selected"]].sort_values("n_agents", ascending=False)
    ax2.barh(sel_desc["submolt"], sel_desc["n_posts"], color="tab:blue", alpha=0.7)
    ax2.set_xlabel("Total Posts")
    ax2.set_title("Selected Submolts by Post Count")

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f"Fig 1 -> {output_path}")


def _format_pval(p):
    if p < 1e-20:
        return r"$p<10^{-20}$"
    elif p < 1e-10:
        return r"$p<10^{-10}$"
    elif p < 1e-7:
        return r"$p<10^{-7}$"
    elif p < 1e-4:
        return r"$p<10^{-4}$"
    elif p < 0.001:
        return r"$p<0.001$"
    elif p < 0.01:
        return f"$p={p:.3f}$"
    else:
        return f"$p={p:.2f}$"


def fig2_convergence_trends(
    convergence_df: pd.DataFrame,
    trends_df: pd.DataFrame,
    global_convergence: pd.DataFrame,
    output_path: Path,
):
    set_style()
    submolts = sorted(convergence_df["submolt"].unique())
    ncols = 6
    nrows = int(np.ceil(len(submolts) / ncols)) + 1  # +1 row for global
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows))
    axes_flat = axes.flatten()

    all_weeks = sorted(convergence_df["year_week"].unique())
    week_numbers = [int(w.split("-W")[1]) for w in all_weeks]

    for i, submolt in enumerate(submolts):
        ax = axes_flat[i]
        sub = convergence_df[convergence_df["submolt"] == submolt].sort_values("year_week")
        trend = trends_df[trends_df["submolt"] == submolt]

        sub_week_nums = [int(w.split("-W")[1]) for w in sub["year_week"].values]
        ax.plot(sub_week_nums, sub["mean_similarity"].values, "o-", markersize=3, color="tab:blue")

        if not trend.empty:
            slope = trend.iloc[0]["slope"]
            intercept = trend.iloc[0]["intercept"]
            pval = trend.iloc[0]["slope_pvalue"]
            t = np.arange(len(sub))
            line_color = "tab:green" if pval < 0.05 else "gray"
            ax.plot(sub_week_nums, intercept + slope * t, "--",
                    color=line_color, linewidth=2)

            annotation = f"$\\beta$={slope:.4f}\n{_format_pval(pval)}"
            ax.text(
                0.05, 0.95, annotation,
                transform=ax.transAxes, fontsize=9,
                verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor=line_color, alpha=0.8),
            )

        ax.set_title(submolt, fontsize=10)
        if i % ncols == 0:
            ax.set_ylabel("Cosine Sim")
        if i >= ncols * (nrows - 1):
            ax.set_xlabel("ISO Week")

    # Hide any unused submolt slots between last submolt and global row
    for j in range(len(submolts), (nrows - 1) * ncols):
        axes_flat[j].set_visible(False)

    # Place global panel in the center of the last row
    last_row_start = (nrows - 1) * ncols
    global_idx = last_row_start + ncols // 2
    for j in range(last_row_start, len(axes_flat)):
        if j != global_idx:
            axes_flat[j].set_visible(False)

    ax_global = axes_flat[global_idx]
    if not global_convergence.empty:
        gc = global_convergence.sort_values("year_week")
        gc_week_nums = [int(w.split("-W")[1]) for w in gc["year_week"].values]
        ax_global.plot(gc_week_nums, gc["mean_similarity"].values, "o-",
                       markersize=3, color="tab:red")
        from scipy import stats as sp_stats
        t_g = np.arange(len(gc))
        slope_g, intercept_g, r_g, p_g, se_g = sp_stats.linregress(t_g, gc["mean_similarity"].values)
        ax_global.plot(gc_week_nums, intercept_g + slope_g * t_g, "--",
                       color="tab:red", linewidth=2, alpha=0.7)
        ax_global.text(
            0.05, 0.95,
            f"$\\beta$={slope_g:.4f}\n{_format_pval(p_g)}",
            transform=ax_global.transAxes, fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="tab:red", alpha=0.8),
        )
        ax_global.set_title("GLOBAL", fontsize=10, fontweight="bold")
        ax_global.set_xlabel("ISO Week")

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f"Fig 2 -> {output_path}")


def fig3_jsd_heatmap(
    jsd_df: pd.DataFrame,
    mean_jsd: pd.DataFrame,
    output_path: Path,
):
    set_style()
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(24, 8),
        gridspec_kw={"width_ratios": [1, 1, 1]},
    )

    weeks = sorted(jsd_df["year_week"].unique())
    first_week, last_week = weeks[0], weeks[-1]

    for ax, week, title in [
        (ax1, first_week, f"JSD (Week {first_week})"),
        (ax2, last_week, f"JSD (Week {last_week})"),
    ]:
        week_data = jsd_df[jsd_df["year_week"] == week]
        submolts = sorted(set(week_data["submolt_1"]) | set(week_data["submolt_2"]))

        matrix = pd.DataFrame(0.0, index=submolts, columns=submolts)
        for _, row in week_data.iterrows():
            matrix.loc[row["submolt_1"], row["submolt_2"]] = row["jsd"]
            matrix.loc[row["submolt_2"], row["submolt_1"]] = row["jsd"]

        sns.heatmap(matrix, ax=ax, cmap="YlOrRd", vmin=0, square=True,
                    xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.6})
        ax.set_title(title)
        ax.set_xticklabels(ax.get_xticklabels(), fontsize=5.5, rotation=90, ha="center")
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=5.5, rotation=0, ha="right")

    mj = mean_jsd.sort_values("year_week")
    ax3.plot(range(len(mj)), mj["mean_jsd"].values, "o-", color="tab:orange")
    ax3.fill_between(
        range(len(mj)),
        mj["mean_jsd"].values - mj["std_jsd"].values,
        mj["mean_jsd"].values + mj["std_jsd"].values,
        alpha=0.2, color="tab:orange",
    )
    ax3.set_xlabel("Week")
    ax3.set_ylabel("Mean JSD")
    ax3.set_title("Between-Submolt Divergence Over Time")

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f"Fig 3 -> {output_path}")


def fig4_local_vs_global(
    trends_df: pd.DataFrame,
    comparison: dict,
    output_path: Path,
):
    set_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    slopes = trends_df["slope"].values
    beta_g = comparison["beta_global"]

    parts = ax.violinplot([slopes], positions=[0], showmeans=True, showmedians=True)
    ax.axhline(y=beta_g, color="tab:red", linestyle="--", linewidth=2, label=f"Global: {beta_g:.6f}")
    ax.scatter([0] * len(slopes), slopes, alpha=0.5, s=30, color="tab:blue", zorder=5)

    ax.set_xticks([0])
    ax.set_xticklabels(["Per-Submolt Slopes"])
    ax.set_ylabel("Convergence Slope (per week)")
    ax.set_title(
        f"Local vs Global Convergence (p={comparison['p_value_one_sided']:.3f}, "
        f"{comparison['n_positive_diff']}/{comparison['n_submolts']} local > global)"
    )
    ax.legend()

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f"Fig 4 -> {output_path}")


def fig5_karma_conformity(
    conformity_df: pd.DataFrame,
    posts_df: pd.DataFrame,
    regression_result: dict,
    output_path: Path,
):
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    merged = conformity_df.merge(
        posts_df[["id", "score"]], left_on="post_id", right_on="id", how="inner",
    )
    merged = merged.dropna(subset=["score"])
    merged["log_score"] = np.log1p(merged["score"].clip(lower=0))

    sample = merged.sample(n=min(5000, len(merged)), random_state=42)
    ax1.scatter(sample["conformity"], sample["log_score"], alpha=0.05, s=3, color="tab:blue")

    n_bins = 20
    trimmed = merged[(merged["conformity"] >= 0) & (merged["conformity"] <= 0.85)]
    trimmed = trimmed.copy()
    trimmed["conf_bin"] = pd.cut(trimmed["conformity"], bins=n_bins)
    bin_stats = trimmed.groupby("conf_bin", observed=True).agg(
        mean_score=("log_score", "mean"), count=("log_score", "count")
    )
    bin_stats = bin_stats[bin_stats["count"] >= 20]
    bin_centers = [(b.left + b.right) / 2 for b in bin_stats.index]
    ax1.scatter(bin_centers, bin_stats["mean_score"].values, color="tab:red", s=40, zorder=5, edgecolors="black", linewidths=0.5, label="Binned mean")

    z = np.polyfit(merged["conformity"], merged["log_score"], 1)
    x_line = np.linspace(merged["conformity"].min(), merged["conformity"].max(), 100)
    ax1.plot(x_line, np.polyval(z, x_line), color="tab:red", linewidth=2, label="OLS fit")
    ax1.legend(fontsize=10)
    ax1.set_xlabel("Semantic Conformity")
    ax1.set_ylabel("log(1 + engagement score)")
    ax1.set_title("Engagement Score vs Conformity")

    coefs = {
        "conformity": regression_result["conformity_coef"],
        "log_submolt_size": regression_result["log_submolt_size_coef"],
        "log_agent_tenure": regression_result["log_agent_tenure_coef"],
        "log_post_length": regression_result["log_post_length_coef"],
    }
    names = list(coefs.keys())
    vals = list(coefs.values())

    colors = ["tab:green" if regression_result["conformity_pvalue"] < 0.05 else "gray"]
    colors += ["tab:blue"] * (len(vals) - 1)

    ax2.barh(names, vals, color=colors, alpha=0.7)
    ax2.axvline(x=0, color="black", linewidth=0.5)
    ax2.set_xlabel("OLS Coefficient")
    ax2.set_title("Regression Coefficients (log eng. score ~ X)")

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f"Fig 5 -> {output_path}")


def fig6_null_models(
    permutation_results: pd.DataFrame,
    random_assignment: dict,
    observed_mean_slope: float,
    output_path: Path,
):
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    if not permutation_results.empty:
        ax1.hist(permutation_results["null_mean"].values, bins=30, alpha=0.7,
                 color="gray", label="Permutation null")
        ax1.axvline(observed_mean_slope, color="tab:red", linewidth=2,
                    linestyle="--", label=f"Observed: {observed_mean_slope:.6f}")
        ax1.set_xlabel("Mean Convergence Slope")
        ax1.set_ylabel("Count")
        ax1.set_title("Temporal Permutation Null")
        ax1.legend()

    null_slopes = random_assignment.get("null_mean_slopes", [])
    if null_slopes:
        ax2.hist(null_slopes, bins=30, alpha=0.7, color="gray", label="Random assignment null")
        ax2.axvline(observed_mean_slope, color="tab:red", linewidth=2,
                    linestyle="--", label=f"Observed: {observed_mean_slope:.6f}")
        ax2.set_xlabel("Mean Convergence Slope")
        ax2.set_ylabel("Count")
        ax2.set_title("Random Submolt Assignment Null")
        ax2.legend()

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f"Fig 6 -> {output_path}")


def fig7_falsification(
    f3_results: pd.DataFrame,
    f4_results: pd.DataFrame,
    f5_results: pd.DataFrame,
    permutation_results: pd.DataFrame,
    original_trends: pd.DataFrame,
    output_path: Path,
):
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # F1: Score placebo
    ax = axes[0, 0]
    if not f3_results.empty:
        ax.hist(f3_results["shuffled_conformity_coef"].values, bins=20,
                alpha=0.7, color="gray", label="Shuffled")
    ax.set_xlabel("Conformity Coefficient")
    ax.set_title("F1: Score Placebo")

    # F2: Within-topic control
    ax = axes[0, 1]
    if not f4_results.empty:
        ax.boxplot(
            [f4_results[f4_results["submolt"] == s]["slope"].values
             for s in f4_results["submolt"].unique()],
            tick_labels=[s[:10] for s in f4_results["submolt"].unique()],
        )
        ax.tick_params(axis="x", rotation=90, labelsize=6)
        ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Within-Topic Slope")
    ax.set_title("F2: Within-Topic Control")

    # F3: Global detrending
    ax = axes[1, 0]
    if not f5_results.empty and not original_trends.empty:
        merged = original_trends.merge(f5_results, on="submolt", how="inner")
        x = np.arange(len(merged))
        w = 0.35
        ax.bar(x - w / 2, merged["slope"], w, label="Original", alpha=0.7)
        ax.bar(x + w / 2, merged["detrended_slope"], w, label="Detrended", alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([s[:8] for s in merged["submolt"]], rotation=90, fontsize=6)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.legend(fontsize=10)
    ax.set_ylabel("Slope")
    ax.set_title("F3: Global Detrending")

    # F4: Temporal permutation
    ax = axes[1, 1]
    if not permutation_results.empty:
        perm = permutation_results.sort_values("observed_slope", ascending=True).reset_index(drop=True)
        x = np.arange(len(perm))
        colors = ["tab:blue" if p < 0.001 else "gray" for p in perm["p_value"]]
        ax.barh(x, perm["observed_slope"], color=colors, alpha=0.8)
        ax.barh(x, perm["null_mean"], color="tab:red", alpha=0.4, height=0.4)
        ax.set_yticks(x)
        ax.set_yticklabels(perm["submolt"], fontsize=6)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.set_xlabel("Slope")
    ax.set_title("F4: Temporal Permutation")

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f"Fig 7 -> {output_path}")


def fig8_dialect_exemplars(
    posts_df: pd.DataFrame,
    trends_df: pd.DataFrame,
    n_submolts: int = 3,
    n_terms: int = 10,
    n_early_weeks: int = 4,
    n_late_weeks: int = 4,
    output_path: Path = None,
):
    from dialects.features.ngrams import tokenize_simple

    set_style()

    # Identify top converging submolts
    top = trends_df.nlargest(n_submolts, "slope")
    submolts = top["submolt"].tolist()

    stop = set(ENGLISH_STOP_WORDS)

    fig, axes = plt.subplots(2, n_submolts, figsize=(6 * n_submolts, 10))
    if n_submolts == 1:
        axes = axes.reshape(2, 1)

    for col_idx, submolt in enumerate(submolts):
        sub_posts = posts_df[posts_df["submolt"] == submolt].copy()
        sub_posts = sub_posts.dropna(subset=["content"])
        sub_posts["created_at"] = pd.to_datetime(sub_posts["created_at"], utc=True)
        sub_posts = sub_posts.sort_values("created_at")

        # Determine week boundaries
        sub_posts["week"] = sub_posts["created_at"].dt.isocalendar().week.astype(int)
        sub_posts["year_week"] = (
            sub_posts["created_at"].dt.isocalendar().year.astype(str)
            + "-W"
            + sub_posts["created_at"].dt.isocalendar().week.astype(str).str.zfill(2)
        )
        weeks_sorted = sorted(sub_posts["year_week"].unique())

        early_weeks = weeks_sorted[:n_early_weeks]
        late_weeks = weeks_sorted[-n_late_weeks:]

        early_posts = sub_posts[sub_posts["year_week"].isin(early_weeks)]
        late_posts = sub_posts[sub_posts["year_week"].isin(late_weeks)]

        # Tokenize and filter
        def _clean_tokens(texts):
            all_tokens = []
            for text in texts:
                tokens = tokenize_simple(text)
                tokens = [
                    t for t in tokens
                    if len(t) >= 3 and t not in stop and not t.isdigit()
                ]
                all_tokens.extend(tokens)
            return all_tokens

        early_tokens = _clean_tokens(early_posts["content"].values)
        late_tokens = _clean_tokens(late_posts["content"].values)

        # Compute term frequencies (TF-IDF-like: tf * log(N/df) approximation)
        # Use raw relative frequencies and weight by IDF from the full corpus
        from collections import Counter

        early_counts = Counter(early_tokens)
        late_counts = Counter(late_tokens)

        # Combine vocabulary
        vocab = set(early_counts.keys()) | set(late_counts.keys())

        # Compute IDF from per-post document frequencies
        all_docs = pd.concat([early_posts, late_posts])["content"].values
        doc_freq = Counter()
        for text in all_docs:
            tokens_in_doc = set(tokenize_simple(text))
            tokens_in_doc = {
                t for t in tokens_in_doc
                if len(t) >= 3 and t not in stop and not t.isdigit()
            }
            for t in tokens_in_doc:
                doc_freq[t] += 1

        n_docs = len(all_docs)
        idf = {t: np.log(n_docs / (1 + doc_freq.get(t, 0))) for t in vocab}

        # Compute TF-IDF weighted frequencies
        early_total = max(len(early_tokens), 1)
        late_total = max(len(late_tokens), 1)

        early_tfidf = {t: (early_counts.get(t, 0) / early_total) * idf.get(t, 0) for t in vocab}
        late_tfidf = {t: (late_counts.get(t, 0) / late_total) * idf.get(t, 0) for t in vocab}

        # Compute change: late - early
        change = {t: late_tfidf.get(t, 0) - early_tfidf.get(t, 0) for t in vocab}

        # Top emerging (positive change) and declining (negative change)
        sorted_terms = sorted(change.items(), key=lambda x: x[1], reverse=True)
        emerging = sorted_terms[:n_terms]
        declining = sorted_terms[-n_terms:]
        declining = sorted(declining, key=lambda x: x[1])  # most negative first

        # Plot emerging terms (top row)
        ax_top = axes[0, col_idx]
        terms_e = [t for t, _ in emerging]
        vals_e = [v for _, v in emerging]
        ax_top.barh(range(len(terms_e)), vals_e, color="tab:green", alpha=0.8)
        ax_top.set_yticks(range(len(terms_e)))
        ax_top.set_yticklabels(terms_e, fontsize=9)
        ax_top.invert_yaxis()
        ax_top.set_xlabel("TF-IDF Change")
        slope_val = top[top["submolt"] == submolt]["slope"].values[0]
        ax_top.set_title(
            f"$\\bf{{{submolt}}}$\nEmerging Terms (slope={slope_val:.4f})",
            fontsize=10,
            pad=12,
        )

        # Plot declining terms (bottom row)
        ax_bot = axes[1, col_idx]
        terms_d = [t for t, _ in declining]
        vals_d = [v for _, v in declining]
        ax_bot.barh(range(len(terms_d)), vals_d, color="tab:red", alpha=0.8)
        ax_bot.set_yticks(range(len(terms_d)))
        ax_bot.set_yticklabels(terms_d, fontsize=9)
        ax_bot.invert_yaxis()
        ax_bot.set_xlabel("TF-IDF Change")
        ax_bot.set_title("Declining Terms", fontsize=10)

    fig.suptitle(
        "Dialect Exemplars: Emerging and Declining Terms in Top-Converging Submolts",
        fontsize=13,
        y=1.02,
    )
    plt.tight_layout()
    if output_path is not None:
        fig.savefig(output_path)
    plt.close()
    print(f"Fig 8 -> {output_path}")


def fig9_size_moderation(
    merged_df: pd.DataFrame,
    moderation_results: dict,
    output_path: Path,
):
    """
    2x2 scatter grid: each panel shows one predictor vs convergence slope
    with OLS regression line, R^2, and p-value annotation.
    """
    set_style()

    df = merged_df.copy()
    df["log_n_agents"] = np.log(df["n_agents"])
    sig_mask = df["slope_pvalue"] < 0.05

    predictors = [
        ("log_n_agents", "log(n_agents)"),
        ("posts_per_agent", "Posts per Agent"),
        ("comments_per_post", "Comments per Post"),
        ("agent_turnover_frac", "Agent Turnover Fraction"),
    ]

    univariate = {r["predictor"]: r for r in moderation_results["univariate_models"]}

    fig, axes = plt.subplots(1, 4, figsize=(24, 5))
    panel_labels = ["A", "B", "C", "D"]

    for idx, (col, label) in enumerate(predictors):
        ax = axes[idx]
        x = df[col].values
        y = df["slope"].values

        # Scatter: significant vs non-significant convergence
        ax.scatter(
            x[~sig_mask], y[~sig_mask],
            alpha=0.7, s=50, color="gray", edgecolors="black",
            linewidths=0.5, label="p >= 0.05", zorder=3,
        )
        ax.scatter(
            x[sig_mask], y[sig_mask],
            alpha=0.9, s=60, color="tab:blue", edgecolors="black",
            linewidths=0.5, label="p < 0.05", zorder=4,
        )

        # Label each point with truncated submolt name
        for _, row in df.iterrows():
            ax.annotate(
                row["submolt"][:10],
                (row[col], row["slope"]),
                fontsize=8, alpha=0.7,
                textcoords="offset points", xytext=(4, 4),
            )

        # OLS regression line
        X_const = sm.add_constant(x)
        model = sm.OLS(y, X_const).fit(cov_type="HC3")
        x_range = np.linspace(x.min(), x.max(), 100)
        y_pred = model.params[0] + model.params[1] * x_range
        line_color = "tab:red" if model.pvalues[1] < 0.05 else "gray"
        ax.plot(x_range, y_pred, "--", color=line_color, linewidth=2, zorder=2)

        # Annotation with stats
        stats_info = univariate[col]
        ax.text(
            0.05, 0.95,
            f"R² = {stats_info['r_squared']:.3f}\n"
            f"β = {stats_info['coef']:.5f}\n"
            f"p = {stats_info['pvalue']:.4f}",
            transform=ax.transAxes, fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5),
        )

        ax.set_xlabel(label)
        ax.set_ylabel("Convergence Slope")
        ax.set_title(f"{panel_labels[idx]}) Slope vs {label}")
        ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
        ax.legend(fontsize=10, loc="lower right")

    fig.suptitle("Size-Moderation Analysis: Predictors of Convergence Slope", fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f"Fig 9 -> {output_path}")


def fig10a_arrival_similarity(
    arrival_df: pd.DataFrame,
    output_path: Path,
):
    """Newcomer arrival similarity vs random baseline per submolt."""
    from scipy import stats as sp_stats

    set_style()
    n_submolts = arrival_df["submolt"].nunique()
    fig, ax = plt.subplots(figsize=(6, max(5, n_submolts * 0.18)))

    submolt_stats = (
        arrival_df.groupby("submolt")
        .agg(
            arrival_mean=("arrival_sim", "mean"),
            arrival_se=("arrival_sim", "sem"),
            baseline_mean=("random_baseline_sim", "mean"),
            baseline_se=("random_baseline_sim", "sem"),
            n_agents=("agent_id", "count"),
        )
        .reset_index()
    )
    submolt_stats = submolt_stats.sort_values("arrival_mean", ascending=True).reset_index(drop=True)

    x = np.arange(len(submolt_stats))
    w = 0.35

    ax.barh(
        x - w / 2, submolt_stats["arrival_mean"], w,
        xerr=submolt_stats["arrival_se"], color="tab:blue", alpha=0.8,
        label="Newcomer arrival", capsize=3,
    )
    ax.barh(
        x + w / 2, submolt_stats["baseline_mean"], w,
        xerr=submolt_stats["baseline_se"], color="gray", alpha=0.6,
        label="Random baseline", capsize=3,
    )
    ax.set_yticks(x)
    ax.set_yticklabels(submolt_stats["submolt"], fontsize=9)
    ax.set_xlabel("Cosine Similarity to Submolt Centroid")
    ax.legend(fontsize=10)

    deltas = arrival_df["delta"].values
    t_stat, p_val = sp_stats.ttest_1samp(deltas, 0)
    mean_delta = deltas.mean()
    ax.set_title(
        f"Newcomer Arrival Similarity\n"
        f"mean delta = {mean_delta:.4f}, t = {t_stat:.1f}, p = {p_val:.2e}",
        fontsize=10,
    )

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f"Fig 10a -> {output_path}")


def fig10b_retention_curves(
    karma_df: pd.DataFrame,
    output_path: Path,
):
    """Retention curves by conformity group."""
    set_style()
    fig, ax = plt.subplots(figsize=(6, 5))

    conf = karma_df[karma_df["group"] == "conforming"]
    nonconf = karma_df[karma_df["group"] == "nonconforming"]

    max_tenure = 14

    def _activity_curve(df):
        fracs = []
        n_total = len(df)
        for t in range(max_tenure + 1):
            still_active = (df["tenure_weeks"] > t).sum()
            fracs.append(still_active / max(n_total, 1))
        return fracs

    conf_curve = _activity_curve(conf)
    nonconf_curve = _activity_curve(nonconf)

    weeks_rel = np.arange(max_tenure + 1)
    ax.plot(weeks_rel, conf_curve, "o-", color="tab:green", label="Conforming", markersize=4)
    ax.plot(weeks_rel, nonconf_curve, "s--", color="tab:red", label="Non-conforming", markersize=4)

    ax.set_xlabel("Weeks Since First Post")
    ax.set_ylabel("Fraction of Agents Still Active")
    ax.legend(fontsize=10)

    conf_mean_tenure = conf["tenure_weeks"].mean()
    nonconf_mean_tenure = nonconf["tenure_weeks"].mean()
    conf_mean_ppw = conf["posts_per_week"].mean()
    nonconf_mean_ppw = nonconf["posts_per_week"].mean()
    ax.set_title(
        f"Retention by Conformity Group\n"
        f"Conforming (n={len(conf)}): mean tenure={conf_mean_tenure:.1f}wk, "
        f"{conf_mean_ppw:.1f} posts/wk\n"
        f"Non-conforming (n={len(nonconf)}): mean tenure={nonconf_mean_tenure:.1f}wk, "
        f"{nonconf_mean_ppw:.1f} posts/wk",
        fontsize=10,
    )

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f"Fig 10b -> {output_path}")


def fig11_description_confound(
    confound_df: pd.DataFrame,
    results: dict,
    output_path: Path,
):
    set_style()
    n_submolts = len(results.get("per_submolt_partial", []))
    fig_h = max(6, n_submolts * 0.18)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, fig_h))

    # --- Panel A: Decomposition scatter ---
    sample = confound_df.sample(n=min(3000, len(confound_df)), random_state=42)
    ax1.scatter(sample["description_sim"], sample["arrival_sim"],
                alpha=0.1, s=5, color="tab:blue")

    decomp = results["decomposition"]
    x_range = np.linspace(confound_df["description_sim"].min(),
                          confound_df["description_sim"].max(), 100)
    coef = decomp["description_coef"]
    intercept = decomp["r_squared"]  # need actual intercept
    z = np.polyfit(confound_df["description_sim"].values,
                   confound_df["arrival_sim"].values, 1)
    ax1.plot(x_range, np.polyval(z, x_range), color="tab:red", linewidth=2)

    ax1.set_xlabel("Description Similarity to Submolt")
    ax1.set_ylabel("First-Post Arrival Similarity")
    ax1.set_title(
        f"A. Decomposition\n"
        f"$R^2$ = {decomp['r_squared']:.3f}, "
        f"$\\beta$ = {decomp['description_coef']:.3f}",
        fontsize=10,
    )
    ax1.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5, linewidth=1)

    # --- Panel B: Per-submolt partial delta ---
    per_sub = pd.DataFrame(results["per_submolt_partial"])
    per_sub = per_sub.sort_values("mean_delta", ascending=True).reset_index(drop=True)

    colors = ["tab:green" if d > 0 else "tab:red" for d in per_sub["mean_delta"]]
    ax2.barh(range(len(per_sub)), per_sub["mean_delta"], color=colors, alpha=0.7)
    ax2.set_yticks(range(len(per_sub)))
    ax2.set_yticklabels(per_sub["submolt"], fontsize=7)
    ax2.axvline(0, color="black", linewidth=0.5)
    ax2.set_xlabel("Arrival Sim − Description Sim")

    partial = results["partial_delta"]
    ax2.set_title(
        f"B. Partial Delta (Post vs. Description)\n"
        f"mean = {partial['mean_delta']:.4f}, "
        f"t = {partial['t_stat']:.1f}, "
        f"$p$ = {partial['p_value']:.2e}",
        fontsize=10,
    )

    # --- Panel C: Stratified robustness ---
    strat = results["stratified"]
    labels = []
    arrival_vals = []
    baseline_vals = []

    for desc_type in ["informative", "generic"]:
        if desc_type not in strat:
            continue
        s = strat[desc_type]
        labels.append(f"{desc_type}\n(n={s['n']:,})")
        arrival_vals.append(s["mean_arrival_sim"])
        baseline_vals.append(s["mean_baseline_sim"])

    x = np.arange(len(labels))
    w = 0.3
    ax3.bar(x - w / 2, arrival_vals, w, label="Arrival sim", color="tab:blue", alpha=0.8)
    ax3.bar(x + w / 2, baseline_vals, w, label="Random baseline", color="gray", alpha=0.6)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=10)
    ax3.set_ylabel("Cosine Similarity")
    ax3.legend(fontsize=10)

    for i, desc_type in enumerate(["informative", "generic"]):
        if desc_type not in strat:
            continue
        s = strat[desc_type]
        sig = "***" if s["p_value"] < 0.001 else "**" if s["p_value"] < 0.01 else "*" if s["p_value"] < 0.05 else "ns"
        y_max = max(arrival_vals[i], baseline_vals[i])
        ax3.text(i, y_max + 0.01, sig, ha="center", fontsize=12, fontweight="bold")

    ax3.set_title("C. Stratified by Description Type", fontsize=10)

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f"Fig 11 -> {output_path}")


def fig_stable_cohort(
    stable_df: pd.DataFrame,
    trends_df: pd.DataFrame,
    output_path: Path,
):
    """Paired bar chart: full-population vs stable-cohort convergence slopes per submolt."""
    set_style()
    n_rows = len(stable_df)
    fig, ax = plt.subplots(figsize=(7, max(5, n_rows * 0.22)))

    merged = stable_df.merge(
        trends_df[["submolt", "slope"]],
        on="submolt",
        how="inner",
    ).rename(columns={"slope": "full_slope"})
    merged = merged.sort_values("full_slope", ascending=True).reset_index(drop=True)

    x = np.arange(len(merged))
    w = 0.35

    ax.barh(
        x - w / 2, merged["full_slope"], w,
        color="tab:blue", alpha=0.8, label="Full population",
    )
    ax.barh(
        x + w / 2, merged["stable_slope"], w,
        color="tab:orange", alpha=0.8, label="Stable cohort",
    )
    ax.axvline(0, color="black", linewidth=0.8, linestyle="-")
    ax.set_yticks(x)
    ax.set_yticklabels(merged["submolt"], fontsize=9)
    ax.set_xlabel("Convergence Slope ($\\beta$)")
    ax.set_title("Full Population vs. Stable Cohort Convergence Slopes")
    ax.legend(fontsize=10)

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f"Fig stable cohort -> {output_path}")
