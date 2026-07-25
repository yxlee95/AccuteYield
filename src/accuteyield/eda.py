from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal, mannwhitneyu, wilcoxon
from sklearn.preprocessing import OneHotEncoder

from .config import OUTPUT_DIR
from .features import build_prematch_features
from .modeling import FEATURE_COLUMNS


EDA_OUTPUT_DIR = OUTPUT_DIR / "eda"
FIGURES_DIR = EDA_OUTPUT_DIR / "figures"

sns.set_theme(style="whitegrid")


def _missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df)) * 100.0
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(dtype) for dtype in df.dtypes],
            "missing_count": missing_count.values,
            "missing_pct": missing_pct.values,
        }
    )
    return summary.sort_values(["missing_count", "missing_pct"], ascending=False).reset_index(drop=True)


def _outlier_summary_iqr(df: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for column in numeric_columns:
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if series.empty:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((series < lower) | (series > upper)).sum())

        rows.append(
            {
                "column": column,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": lower,
                "upper_bound": upper,
                "outlier_count": outlier_count,
                "outlier_pct": (outlier_count / len(series)) * 100.0,
            }
        )

    return pd.DataFrame(rows).sort_values("outlier_pct", ascending=False).reset_index(drop=True)


def _describe_numeric(df: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    numeric_df = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
    desc = numeric_df.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    desc["skew"] = numeric_df.skew(numeric_only=True)
    return desc.reset_index(names="column")


def _one_hot_summary(features_df: pd.DataFrame) -> dict[str, object]:
    categorical_columns = ["HomeTeam", "AwayTeam"]
    encoder = OneHotEncoder(handle_unknown="ignore")
    encoded = encoder.fit_transform(features_df[categorical_columns])

    category_counts = {
        column: int(features_df[column].nunique(dropna=True)) for column in categorical_columns
    }
    top_categories = {
        column: features_df[column].value_counts().head(10).to_dict() for column in categorical_columns
    }

    return {
        "categorical_columns": categorical_columns,
        "category_counts": category_counts,
        "encoded_shape": [int(encoded.shape[0]), int(encoded.shape[1])],
        "sparse_matrix_density": float(encoded.nnz / (encoded.shape[0] * encoded.shape[1])),
        "feature_name_sample": encoder.get_feature_names_out(categorical_columns)[:20].tolist(),
        "top_categories": top_categories,
    }


def _one_hot_encoded_frame(features_df: pd.DataFrame) -> pd.DataFrame:
    categorical_columns = ["HomeTeam", "AwayTeam"]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoded_array = encoder.fit_transform(features_df[categorical_columns])
    encoded_columns = encoder.get_feature_names_out(categorical_columns)
    return pd.DataFrame(encoded_array, columns=encoded_columns, index=features_df.index)


def _correlation_analysis(features_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    engineered = features_df.copy()
    engineered["ResultCode"] = engineered["Result"].map({"H": 1.0, "D": 0.0, "A": -1.0})

    numeric_feature_columns = [
        column for column in FEATURE_COLUMNS if pd.api.types.is_numeric_dtype(engineered[column])
    ]
    corr_input_columns = numeric_feature_columns + ["TotalGoals", "HomeScore", "AwayScore", "ResultCode"]
    corr_input = engineered[corr_input_columns].apply(pd.to_numeric, errors="coerce")
    corr_matrix = corr_input.corr(numeric_only=True)

    target_rows: list[dict[str, float | str]] = []
    for target in ["TotalGoals", "ResultCode"]:
        for feature in numeric_feature_columns:
            value = corr_matrix.loc[feature, target]
            if pd.isna(value):
                continue
            target_rows.append(
                {
                    "target": target,
                    "feature": feature,
                    "correlation": float(value),
                    "abs_correlation": float(abs(value)),
                }
            )

    target_corr = pd.DataFrame(target_rows).sort_values(
        ["target", "abs_correlation"], ascending=[True, False]
    ).reset_index(drop=True)

    high_corr_rows: list[dict[str, float | str]] = []
    feature_corr = corr_matrix.loc[numeric_feature_columns, numeric_feature_columns]
    for idx, col_a in enumerate(numeric_feature_columns):
        for col_b in numeric_feature_columns[idx + 1 :]:
            value = feature_corr.loc[col_a, col_b]
            if pd.isna(value):
                continue
            if abs(value) >= 0.8:
                high_corr_rows.append(
                    {
                        "feature_a": col_a,
                        "feature_b": col_b,
                        "correlation": float(value),
                        "abs_correlation": float(abs(value)),
                    }
                )

    high_corr = pd.DataFrame(high_corr_rows).sort_values("abs_correlation", ascending=False).reset_index(drop=True)
    return corr_matrix, target_corr, high_corr


def _safe_plot_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned.strip("_") or "feature"


def _save_density_plots(df: pd.DataFrame, columns: list[str], output_dir: Path) -> list[str]:
    saved_paths: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for column in columns:
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if series.empty:
            continue

        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.kdeplot(series, fill=True, ax=ax)
        ax.set_title(f"Density: {column}")
        ax.set_xlabel(column)
        fig.tight_layout()
        out_path = output_dir / f"{_safe_plot_name(column)}.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        saved_paths.append(str(out_path))
    return saved_paths


def _save_boxplots(df: pd.DataFrame, columns: list[str], output_dir: Path) -> list[str]:
    saved_paths: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for column in columns:
        series = pd.to_numeric(df[column], errors="coerce")
        if series.dropna().empty:
            continue

        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.boxplot(x=series, ax=ax)
        ax.set_title(f"Boxplot: {column}")
        ax.set_xlabel(column)
        fig.tight_layout()
        out_path = output_dir / f"{_safe_plot_name(column)}.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        saved_paths.append(str(out_path))
    return saved_paths


def _save_histograms(df: pd.DataFrame, columns: list[str], output_dir: Path) -> list[str]:
    saved_paths: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for column in columns:
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if series.empty:
            continue

        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.histplot(series, kde=False, bins=30, ax=ax)
        ax.set_title(f"Histogram: {column}")
        ax.set_xlabel(column)
        fig.tight_layout()
        out_path = output_dir / f"{_safe_plot_name(column)}.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        saved_paths.append(str(out_path))
    return saved_paths


def _save_scatter_plots(df: pd.DataFrame, columns: list[str], y_col: str, output_dir: Path) -> list[str]:
    saved_paths: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    if y_col not in df.columns:
        return saved_paths

    plot_df = df.copy()
    plot_df[y_col] = pd.to_numeric(plot_df[y_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[y_col])
    if plot_df.empty:
        return saved_paths

    for column in columns:
        if column == y_col:
            continue
        x_series = pd.to_numeric(plot_df[column], errors="coerce")
        temp = pd.DataFrame({"x": x_series, "y": plot_df[y_col]}).dropna()
        if temp.empty:
            continue

        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(data=temp, x="x", y="y", alpha=0.45, s=22, ax=ax)
        ax.set_title(f"Scatter: {column} vs {y_col}")
        ax.set_xlabel(column)
        ax.set_ylabel(y_col)
        fig.tight_layout()
        out_path = output_dir / f"{_safe_plot_name(column)}_vs_{_safe_plot_name(y_col)}.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        saved_paths.append(str(out_path))

    return saved_paths


def _save_correlation_heatmap(corr_matrix: pd.DataFrame, target_corr: pd.DataFrame, output_dir: Path) -> list[str]:
    saved_paths: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    target_top_features = target_corr.groupby("target").head(8)["feature"].tolist()
    selected_features = list(dict.fromkeys(target_top_features))
    selected = selected_features + ["TotalGoals", "ResultCode"]
    selected = [column for column in selected if column in corr_matrix.columns]
    if not selected:
        return saved_paths

    heatmap_df = corr_matrix.loc[selected, selected]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(heatmap_df, cmap="coolwarm", center=0.0, ax=ax)
    ax.set_title("Correlation Heatmap (Top Features and Targets)")
    fig.tight_layout()
    out_path = output_dir / "correlation_heatmap_top_features.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    saved_paths.append(str(out_path))
    return saved_paths


def _save_encoded_histograms(one_hot_df: pd.DataFrame, output_dir: Path) -> list[str]:
    saved_paths: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for column in one_hot_df.columns:
        series = pd.to_numeric(one_hot_df[column], errors="coerce").dropna()
        if series.empty:
            continue
        value_counts = series.round().astype(int).value_counts().reindex([0, 1], fill_value=0)

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(x=["0", "1"], y=value_counts.values, ax=ax)
        ax.set_title(f"Encoded Histogram: {column}")
        ax.set_xlabel("Encoded value")
        ax.set_ylabel("Count")
        fig.tight_layout()
        out_path = output_dir / f"{_safe_plot_name(column)}.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        saved_paths.append(str(out_path))

    return saved_paths


def _save_raw_missing_plots(matches_df: pd.DataFrame, output_dir: Path) -> list[str]:
    saved_paths: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    missing_counts = matches_df.isna().sum().sort_values(ascending=False)
    missing_counts = missing_counts[missing_counts > 0]

    if not missing_counts.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(x=missing_counts.index, y=missing_counts.values, ax=ax)
        ax.set_title("Raw Data Missing Counts by Column")
        ax.set_ylabel("Missing count")
        ax.set_xlabel("Column")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        out_path = output_dir / "raw_missing_barplot.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        saved_paths.append(str(out_path))

    sampled = matches_df.copy()
    if len(sampled) > 400:
        sampled = sampled.sample(n=400, random_state=42)
    missing_map = sampled.isna().astype(int)
    if missing_map.values.sum() > 0:
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.heatmap(missing_map, cbar=False, ax=ax)
        ax.set_title("Raw Data Missingness Heatmap (Sampled Rows)")
        ax.set_xlabel("Columns")
        ax.set_ylabel("Rows")
        fig.tight_layout()
        out_path = output_dir / "raw_missing_heatmap.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        saved_paths.append(str(out_path))

    return saved_paths


def _save_raw_outlier_plots(matches_df: pd.DataFrame, raw_outliers: pd.DataFrame, output_dir: Path) -> list[str]:
    saved_paths: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    top_cols = raw_outliers.head(10)["column"].tolist() if not raw_outliers.empty else []
    top_cols = [column for column in top_cols if column in matches_df.columns]

    for column in top_cols:
        series = pd.to_numeric(matches_df[column], errors="coerce").dropna()
        if series.empty:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        sns.boxplot(x=series, ax=axes[0])
        axes[0].set_title(f"Raw Boxplot: {column}")
        axes[0].set_xlabel(column)

        sns.histplot(series, bins=30, ax=axes[1])
        axes[1].set_title(f"Raw Histogram: {column}")
        axes[1].set_xlabel(column)

        fig.tight_layout()
        out_path = output_dir / f"{_safe_plot_name(column)}_raw_outlier_profile.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        saved_paths.append(str(out_path))

    return saved_paths


def _hypothesis_tests(features_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    df = features_df.copy()

    # H1: Total goals distribution differs across H/D/A result groups.
    h_goals = pd.to_numeric(df.loc[df["Result"] == "H", "TotalGoals"], errors="coerce").dropna()
    d_goals = pd.to_numeric(df.loc[df["Result"] == "D", "TotalGoals"], errors="coerce").dropna()
    a_goals = pd.to_numeric(df.loc[df["Result"] == "A", "TotalGoals"], errors="coerce").dropna()
    if not h_goals.empty and not d_goals.empty and not a_goals.empty:
        stat, p_value = kruskal(h_goals, d_goals, a_goals)
        rows.append(
            {
                "hypothesis": "TotalGoals differs across match result groups (H/D/A)",
                "test": "Kruskal-Wallis",
                "test_statistic": float(stat),
                "p_value": float(p_value),
                "alpha": 0.05,
                "reject_h0": bool(p_value < 0.05),
            }
        )

    # H2: Home wins have larger elo_diff than non-home wins.
    home_win_elo = pd.to_numeric(df.loc[df["Result"] == "H", "elo_diff"], errors="coerce").dropna()
    non_home_win_elo = pd.to_numeric(df.loc[df["Result"] != "H", "elo_diff"], errors="coerce").dropna()
    if not home_win_elo.empty and not non_home_win_elo.empty:
        stat, p_value = mannwhitneyu(home_win_elo, non_home_win_elo, alternative="greater")
        rows.append(
            {
                "hypothesis": "elo_diff is greater for home wins than non-home wins",
                "test": "Mann-Whitney U (one-sided)",
                "test_statistic": float(stat),
                "p_value": float(p_value),
                "alpha": 0.05,
                "reject_h0": bool(p_value < 0.05),
            }
        )

    # H3: Home and away rest-day distributions differ.
    paired_rest = df[["home_rest_days", "away_rest_days"]].apply(pd.to_numeric, errors="coerce").dropna()
    if not paired_rest.empty:
        diff = paired_rest["home_rest_days"] - paired_rest["away_rest_days"]
        if not np.allclose(diff.values, 0.0):
            stat, p_value = wilcoxon(paired_rest["home_rest_days"], paired_rest["away_rest_days"])
            rows.append(
                {
                    "hypothesis": "home_rest_days and away_rest_days have equal distribution",
                    "test": "Wilcoxon signed-rank",
                    "test_statistic": float(stat),
                    "p_value": float(p_value),
                    "alpha": 0.05,
                    "reject_h0": bool(p_value < 0.05),
                }
            )

    return pd.DataFrame(rows)


def run_eda(matches_df: pd.DataFrame) -> dict[str, object]:
    """Execute full EDA pipeline and generate reports + plots.
    
    Args:
        matches_df: Raw match data from load_matches()
    
    Returns:
        Dict with report path, counts of generated artifacts (plots, missing/outlier analysis, tests).
    """
    EDA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw_missing = _missing_summary(matches_df)
    raw_numeric_columns = matches_df.select_dtypes(include=[np.number]).columns.tolist()
    raw_outliers = _outlier_summary_iqr(matches_df, raw_numeric_columns)
    raw_describe = _describe_numeric(matches_df, raw_numeric_columns)

    feature_df = build_prematch_features(matches_df)
    model_input_df = feature_df[FEATURE_COLUMNS + ["Result", "TotalGoals", "HomeScore", "AwayScore"]].copy()
    engineered_missing = _missing_summary(model_input_df)
    engineered_numeric_columns = model_input_df.select_dtypes(include=[np.number]).columns.tolist()
    engineered_outliers = _outlier_summary_iqr(model_input_df, engineered_numeric_columns)
    engineered_describe = _describe_numeric(model_input_df, engineered_numeric_columns)

    one_hot_info = _one_hot_summary(feature_df)
    one_hot_df = _one_hot_encoded_frame(feature_df)
    corr_matrix, target_corr, high_corr = _correlation_analysis(feature_df)
    hypothesis_df = _hypothesis_tests(feature_df)

    model_input_df["ResultCode"] = model_input_df["Result"].map({"H": 1.0, "D": 0.0, "A": -1.0})
    available_plot_columns = [
        column for column in model_input_df.select_dtypes(include=[np.number]).columns.tolist() if column != "ResultCode"
    ]

    saved_plots = []
    if available_plot_columns:
        saved_plots.extend(
            _save_density_plots(model_input_df, available_plot_columns, FIGURES_DIR / "numeric_density")
        )
        saved_plots.extend(_save_boxplots(model_input_df, available_plot_columns, FIGURES_DIR / "numeric_boxplot"))
        saved_plots.extend(_save_histograms(model_input_df, available_plot_columns, FIGURES_DIR / "numeric_histogram"))
        saved_plots.extend(
            _save_scatter_plots(model_input_df, available_plot_columns, "TotalGoals", FIGURES_DIR / "numeric_scatter_total_goals")
        )
        saved_plots.extend(
            _save_scatter_plots(model_input_df, available_plot_columns, "ResultCode", FIGURES_DIR / "numeric_scatter_result_code")
        )
        saved_plots.extend(_save_correlation_heatmap(corr_matrix, target_corr, FIGURES_DIR / "correlation"))

    encoded_plots = _save_encoded_histograms(one_hot_df, FIGURES_DIR / "encoded_histogram")
    saved_plots.extend(encoded_plots)

    raw_missing_plots = _save_raw_missing_plots(matches_df, FIGURES_DIR / "raw_missing")
    raw_outlier_plots = _save_raw_outlier_plots(matches_df, raw_outliers, FIGURES_DIR / "raw_outlier")
    saved_plots.extend(raw_missing_plots)
    saved_plots.extend(raw_outlier_plots)

    raw_missing.to_csv(EDA_OUTPUT_DIR / "raw_missing_values.csv", index=False)
    raw_outliers.to_csv(EDA_OUTPUT_DIR / "raw_outlier_iqr_summary.csv", index=False)
    raw_describe.to_csv(EDA_OUTPUT_DIR / "raw_numeric_summary.csv", index=False)

    feature_df.to_csv(EDA_OUTPUT_DIR / "engineered_features_full.csv", index=False)
    model_input_df.to_csv(EDA_OUTPUT_DIR / "engineered_model_input_full.csv", index=False)
    engineered_missing.to_csv(EDA_OUTPUT_DIR / "engineered_missing_values.csv", index=False)
    engineered_outliers.to_csv(EDA_OUTPUT_DIR / "engineered_outlier_iqr_summary.csv", index=False)
    engineered_describe.to_csv(EDA_OUTPUT_DIR / "engineered_numeric_summary.csv", index=False)

    corr_matrix.to_csv(EDA_OUTPUT_DIR / "engineered_correlation_matrix.csv")
    target_corr.to_csv(EDA_OUTPUT_DIR / "engineered_target_correlations.csv", index=False)
    high_corr.to_csv(EDA_OUTPUT_DIR / "engineered_high_feature_correlations.csv", index=False)
    hypothesis_df.to_csv(EDA_OUTPUT_DIR / "hypothesis_tests.csv", index=False)
    one_hot_df.to_csv(EDA_OUTPUT_DIR / "one_hot_encoded_features.csv", index=False)
    (EDA_OUTPUT_DIR / "one_hot_summary.json").write_text(json.dumps(one_hot_info, indent=2), encoding="utf-8")

    report_path = EDA_OUTPUT_DIR / "eda_report.md"
    report = [
        "# EDA Report",
        "",
        "## Dataset Coverage",
        f"- Rows: {len(matches_df)}",
        f"- Columns: {matches_df.shape[1]}",
        f"- Seasons: {matches_df['Season'].nunique()}",
        "",
        "## Missing Values",
        "Top missing columns in raw data (count > 0):",
    ]

    raw_missing_nonzero = raw_missing[raw_missing["missing_count"] > 0].head(15)
    if raw_missing_nonzero.empty:
        report.append("- No missing values in raw columns.")
    else:
        for row in raw_missing_nonzero.itertuples(index=False):
            report.append(f"- {row.column}: {int(row.missing_count)} ({row.missing_pct:.2f}%)")

    report.extend(
        [
            "",
            "## Outlier Study (IQR Rule)",
            "Top raw numeric columns by outlier percentage:",
        ]
    )
    for row in raw_outliers.head(10).itertuples(index=False):
        report.append(f"- {row.column}: {int(row.outlier_count)} ({row.outlier_pct:.2f}%)")

    report.extend(
        [
            "",
            "## Feature Generation and One-Hot Encoding",
            f"- Engineered feature rows: {len(feature_df)}",
            f"- Model input columns: {len(FEATURE_COLUMNS)}",
            f"- One-hot encoded matrix shape: {one_hot_info['encoded_shape'][0]} x {one_hot_info['encoded_shape'][1]}",
            f"- One-hot density: {one_hot_info['sparse_matrix_density']:.6f}",
            f"- HomeTeam categories: {one_hot_info['category_counts']['HomeTeam']}",
            f"- AwayTeam categories: {one_hot_info['category_counts']['AwayTeam']}",
            "",
            "## Correlation Study",
            "Strongest correlations with target variables:",
        ]
    )

    for target in ["TotalGoals", "ResultCode"]:
        top = target_corr[target_corr["target"] == target].head(8)
        report.append(f"- {target} top correlations:")
        if top.empty:
            report.append("  - No valid correlations found.")
        else:
            for row in top.itertuples(index=False):
                report.append(f"  - {row.feature}: {row.correlation:.4f}")

    report.extend(
        [
            "",
            "Highly collinear engineered feature pairs (|corr| >= 0.80):",
        ]
    )
    if high_corr.empty:
        report.append("- No feature pairs crossed the high-correlation threshold.")
    else:
        for row in high_corr.head(15).itertuples(index=False):
            report.append(f"- {row.feature_a} vs {row.feature_b}: {row.correlation:.4f}")

    report.extend(
        [
            "",
            "## Hypothesis Testing",
        ]
    )
    if hypothesis_df.empty:
        report.append("- No hypothesis tests were run due to insufficient valid data.")
    else:
        for row in hypothesis_df.itertuples(index=False):
            decision = "Reject H0" if row.reject_h0 else "Fail to reject H0"
            report.append(
                f"- {row.test}: {row.hypothesis} | statistic={row.test_statistic:.4f}, p={row.p_value:.6g}, decision={decision}"
            )

    report.extend(
        [
            "",
            "## Visual Diagnostics",
            "Saved plot folders:",
        ]
    )
    if not saved_plots:
        report.append("- No plots were generated.")
    else:
        report.append(f"- numeric_density: {len(list((FIGURES_DIR / 'numeric_density').glob('*.png')))} plots")
        report.append(f"- numeric_boxplot: {len(list((FIGURES_DIR / 'numeric_boxplot').glob('*.png')))} plots")
        report.append(f"- numeric_histogram: {len(list((FIGURES_DIR / 'numeric_histogram').glob('*.png')))} plots")
        report.append(
            f"- numeric_scatter_total_goals: {len(list((FIGURES_DIR / 'numeric_scatter_total_goals').glob('*.png')))} plots"
        )
        report.append(
            f"- numeric_scatter_result_code: {len(list((FIGURES_DIR / 'numeric_scatter_result_code').glob('*.png')))} plots"
        )
        report.append(f"- encoded_histogram: {len(list((FIGURES_DIR / 'encoded_histogram').glob('*.png')))} plots")
        report.append(f"- correlation: {len(list((FIGURES_DIR / 'correlation').glob('*.png')))} plots")
        report.append(f"- raw_missing: {len(list((FIGURES_DIR / 'raw_missing').glob('*.png')))} plots")
        report.append(f"- raw_outlier: {len(list((FIGURES_DIR / 'raw_outlier').glob('*.png')))} plots")

    report.extend(
        [
            "",
            "## Output Artifacts",
            "- raw_missing_values.csv",
            "- raw_outlier_iqr_summary.csv",
            "- raw_numeric_summary.csv",
            "- engineered_features_full.csv",
            "- engineered_model_input_full.csv",
            "- engineered_missing_values.csv",
            "- engineered_outlier_iqr_summary.csv",
            "- engineered_numeric_summary.csv",
            "- one_hot_summary.json",
            "- engineered_correlation_matrix.csv",
            "- engineered_target_correlations.csv",
            "- engineered_high_feature_correlations.csv",
            "- hypothesis_tests.csv",
            "- one_hot_encoded_features.csv",
            "- figures/numeric_density/*.png",
            "- figures/numeric_boxplot/*.png",
            "- figures/numeric_histogram/*.png",
            "- figures/numeric_scatter_total_goals/*.png",
            "- figures/numeric_scatter_result_code/*.png",
            "- figures/encoded_histogram/*.png",
            "- figures/correlation/*.png",
            "- figures/raw_missing/*.png",
            "- figures/raw_outlier/*.png",
        ]
    )

    report_path.write_text("\n".join(report), encoding="utf-8")

    summary = {
        "report_path": str(report_path),
        "raw_missing_columns": int((raw_missing["missing_count"] > 0).sum()),
        "raw_outlier_columns": int((raw_outliers["outlier_count"] > 0).sum()),
        "engineered_missing_columns": int((engineered_missing["missing_count"] > 0).sum()),
        "engineered_high_corr_pairs": int(len(high_corr)),
        "one_hot_encoded_features": int(one_hot_info["encoded_shape"][1]),
        "hypothesis_tests_run": int(len(hypothesis_df)),
        "plots_generated_total": int(len(saved_plots)),
        "plot_group_counts": {
            "numeric_density": int(len(list((FIGURES_DIR / "numeric_density").glob("*.png")))),
            "numeric_boxplot": int(len(list((FIGURES_DIR / "numeric_boxplot").glob("*.png")))),
            "numeric_histogram": int(len(list((FIGURES_DIR / "numeric_histogram").glob("*.png")))),
            "numeric_scatter_total_goals": int(
                len(list((FIGURES_DIR / "numeric_scatter_total_goals").glob("*.png")))
            ),
            "numeric_scatter_result_code": int(
                len(list((FIGURES_DIR / "numeric_scatter_result_code").glob("*.png")))
            ),
            "encoded_histogram": int(len(list((FIGURES_DIR / "encoded_histogram").glob("*.png")))),
            "correlation": int(len(list((FIGURES_DIR / "correlation").glob("*.png")))),
            "raw_missing": int(len(list((FIGURES_DIR / "raw_missing").glob("*.png")))),
            "raw_outlier": int(len(list((FIGURES_DIR / "raw_outlier").glob("*.png")))),
        },
    }
    return summary
