"""Model evaluation visualization utilities.

Generates comparison plots of model performance metrics:
- Result models: accuracy (CV vs holdout) and F1 score
- Goals models (total, home, away): MAE (CV vs holdout) and RMSE
- Baseline benchmark lines for reference
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _plot_result_metrics(result_comparison: dict[str, dict[str, float]], baseline_accuracy: float, output_path: Path) -> None:
    """Plot result model accuracy, F1 comparisons.
    
    Args:
        result_comparison: Dict mapping model name to {cv_accuracy, accuracy, macro_f1}
        baseline_accuracy: Baseline accuracy for reference line
        output_path: Where to save PNG
    """
    model_names = list(result_comparison.keys())
    cv_accuracy = [float(result_comparison[name]["cv_accuracy"]) for name in model_names]
    test_accuracy = [float(result_comparison[name]["accuracy"]) for name in model_names]
    macro_f1 = [float(result_comparison[name]["macro_f1"]) for name in model_names]

    x = np.arange(len(model_names))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].bar(x - width / 2, cv_accuracy, width, label="CV Accuracy")
    axes[0].bar(x + width / 2, test_accuracy, width, label="Holdout Accuracy")
    axes[0].axhline(baseline_accuracy, color="red", linestyle="--", linewidth=1.5, label="Baseline Accuracy")
    axes[0].set_title("Result Models: Accuracy")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names, rotation=15)
    axes[0].set_ylabel("Score")
    axes[0].legend()

    axes[1].bar(x, macro_f1, width=0.6, color="#4C78A8")
    axes[1].set_title("Result Models: Macro F1 (Holdout)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_names, rotation=15)
    axes[1].set_ylabel("Score")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_goal_block(
    block_name: str,
    block: dict[str, object],
    output_path: Path,
) -> None:
    """Plot goals model MAE and RMSE comparisons for one target (total/home/away).
    
    Args:
        block_name: Label for plot title (e.g., 'Total Goals Models')
        block: Dict with model_comparison and baseline_mae/baseline_rmse keys
        output_path: Where to save PNG
    """
    comparison = block["model_comparison"]
    model_names = list(comparison.keys())
    cv_mae = [float(comparison[name]["cv_mae"]) for name in model_names]
    holdout_mae = [float(comparison[name]["mae"]) for name in model_names]
    holdout_rmse = [float(comparison[name]["rmse"]) for name in model_names]
    baseline_mae = float(block["baseline_mae"])
    baseline_rmse = float(block["baseline_rmse"])

    x = np.arange(len(model_names))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].bar(x - width / 2, cv_mae, width, label="CV MAE")
    axes[0].bar(x + width / 2, holdout_mae, width, label="Holdout MAE")
    axes[0].axhline(baseline_mae, color="red", linestyle="--", linewidth=1.5, label="Baseline MAE")
    axes[0].set_title(f"{block_name}: MAE")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names, rotation=15)
    axes[0].set_ylabel("Error (lower is better)")
    axes[0].legend()

    axes[1].bar(x, holdout_rmse, width=0.6, color="#72B7B2", label="Holdout RMSE")
    axes[1].axhline(baseline_rmse, color="red", linestyle="--", linewidth=1.5, label="Baseline RMSE")
    axes[1].set_title(f"{block_name}: RMSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_names, rotation=15)
    axes[1].set_ylabel("Error (lower is better)")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def generate_model_evaluation_plots(summary_path: Path, output_dir: Path) -> list[Path]:
    """Load training summary and generate 4 model comparison plots.
    
    Args:
        summary_path: Path to model_summary.json from training
        output_dir: Directory where PNG files are saved
    
    Returns:
        List of 4 generated PNG file paths.
    """
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)

    generated_paths: list[Path] = []

    result_plot_path = output_dir / "result_models_evaluation.png"
    _plot_result_metrics(
        summary["result_model_comparison"],
        float(summary["result_model"]["baseline_accuracy"]),
        result_plot_path,
    )
    generated_paths.append(result_plot_path)

    goals_plot_path = output_dir / "total_goals_models_evaluation.png"
    _plot_goal_block("Total Goals Models", summary["goals_model"], goals_plot_path)
    generated_paths.append(goals_plot_path)

    home_goals_plot_path = output_dir / "home_goals_models_evaluation.png"
    _plot_goal_block("Home Goals Models", summary["home_goals_model"], home_goals_plot_path)
    generated_paths.append(home_goals_plot_path)

    away_goals_plot_path = output_dir / "away_goals_models_evaluation.png"
    _plot_goal_block("Away Goals Models", summary["away_goals_model"], away_goals_plot_path)
    generated_paths.append(away_goals_plot_path)

    return generated_paths
