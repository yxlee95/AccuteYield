"""Generate model evaluation comparison plots from training summary.

Entry point script that creates visual comparisons of model performance:
1. Reads model_summary.json from training outputs
2. Extracts result model (Logistic, XGBoost, CatBoost) accuracy/F1 metrics
3. Extracts goals model (Poisson, XGBoost, CatBoost) MAE/RMSE metrics
4. Generates 4 comparison charts:
   - Result models: CV accuracy, holdout accuracy, macro F1
   - Total goals models: CV MAE, holdout MAE, RMSE
   - Home goals models: CV MAE, holdout MAE, RMSE
   - Away goals models: CV MAE, holdout MAE, RMSE
5. Each chart includes baseline benchmark line for reference

Usage:
    python scripts/plot_model_evaluation.py

Outputs:
    - outputs/figures/model_evaluation/result_models_evaluation.png
    - outputs/figures/model_evaluation/total_goals_models_evaluation.png
    - outputs/figures/model_evaluation/home_goals_models_evaluation.png
    - outputs/figures/model_evaluation/away_goals_models_evaluation.png
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from accuteyield.evaluation_plots import generate_model_evaluation_plots


def main() -> None:
    """Generate evaluation plots from model summary and print paths to stdout."""
    summary_path = PROJECT_ROOT / "outputs" / "model_summary.json"
    output_dir = PROJECT_ROOT / "outputs" / "figures" / "model_evaluation"
    generated = generate_model_evaluation_plots(summary_path, output_dir)

    print("Generated evaluation plots:")
    for path in generated:
        print(f"- {path}")


if __name__ == "__main__":
    main()
