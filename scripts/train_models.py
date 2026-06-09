# File: scripts/train_models.py
# Purpose: Train the current villain calibration models and print a readable
# summary of the resulting action / size artifacts.
#
# This script:
# - loads labeled examples from data/calibration.db
# - trains the current node-specific / hierarchical action models
# - trains the current size models that have enough data
# - saves model artifacts into data/trained_models/
# - writes a JSON summary to data/trained_models/training_summary.json
#
# Run with:
#   python3 scripts/train_models.py

from __future__ import annotations

from pathlib import Path
import sys

# Ensure project root is importable when running:
#   python3 scripts/train_models.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.trainer import train_all_models


def _print_header(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)


def _fmt_metric(value: object) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _print_action_results(summary: dict) -> None:
    print("\nAction models:")
    for result in summary.get("action_model_results", []):
        print("-" * 72)
        print(f"model_name:            {result.get('model_name')}")
        print(f"trained:               {result.get('trained')}")
        print(f"rows:                  {result.get('rows')}")
        print(f"class_counts:          {result.get('class_counts')}")
        print(f"cv_folds:              {result.get('cv_folds')}")
        print(f"cv_log_loss:           {_fmt_metric(result.get('cv_log_loss'))}")
        print(f"cv_balanced_accuracy:  {_fmt_metric(result.get('cv_balanced_accuracy'))}")
        print(f"cv_brier:              {_fmt_metric(result.get('cv_brier'))}")
        print(f"model_path:            {result.get('model_path')}")
        if result.get("note"):
            print(f"note:                  {result.get('note')}")


def _print_size_results(summary: dict) -> None:
    print("\nSize models:")
    for result in summary.get("size_model_results", []):
        print("-" * 72)
        print(f"model_name:            {result.get('model_name')}")
        print(f"trained:               {result.get('trained')}")
        print(f"rows:                  {result.get('rows')}")
        print(f"target:                {result.get('target')}")
        print(f"cv_folds:              {result.get('cv_folds')}")
        print(f"cv_mae:                {_fmt_metric(result.get('cv_mae'))}")
        print(f"cv_median_ae:          {_fmt_metric(result.get('cv_median_ae'))}")
        print(f"model_path:            {result.get('model_path')}")
        if result.get("note"):
            print(f"note:                  {result.get('note')}")


def _print_skipped_models(summary: dict) -> None:
    skipped = summary.get("models_not_trained_yet", [])
    if not skipped:
        return

    print("\nModels not trained yet:")
    for item in skipped:
        print("-" * 72)
        print(f"model_name:            {item.get('model_name')}")
        print(f"reason:                {item.get('reason')}")


def main() -> None:
    db = CalibrationDB()

    _print_header("Training Villain Calibration Models")
    print(f"DB path:               {db.db_path}")
    print()

    summary = train_all_models(db=db)

    print(f"trained_at:            {summary.get('trained_at')}")
    print(f"total_labeled_rows:    {summary.get('total_labeled_rows')}")
    print(f"feature_version_counts:{summary.get('feature_version_counts')}")
    print(f"node_counts:           {summary.get('node_counts')}")
    print(f"action_counts:         {summary.get('action_counts')}")

    _print_action_results(summary)
    _print_size_results(summary)
    _print_skipped_models(summary)

    print("\n" + "=" * 72)
    print("Training complete.")
    print("Artifacts saved under: data/trained_models/")
    print("=" * 72)


if __name__ == "__main__":
    main()