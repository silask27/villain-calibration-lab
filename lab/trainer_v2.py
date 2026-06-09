from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any

from lab.db import CalibrationDB
from lab.features_v3 import derive_predictors_v3
from lab.model_features_v4 import build_v4_feature_dict, categorical_columns_for_node_v4, feature_columns_for_node_v4
from lab.repository import CalibrationRepository

try:
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier
    from sklearn.metrics import balanced_accuracy_score, brier_score_loss, log_loss
    from sklearn.model_selection import StratifiedKFold
except ImportError as exc:
    raise ImportError(
        "lab/trainer_v2.py requires pandas, scikit-learn, and catboost. "
        "Install them with: pip install pandas scikit-learn catboost"
    ) from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINED_MODELS_DIR_V2 = PROJECT_ROOT / "data" / "trained_models_v2"
TRAINING_SUMMARY_PATH_V2 = TRAINED_MODELS_DIR_V2 / "training_summary_v2.json"

RANDOM_SEED_V2 = 42
MIN_ACTION_ROWS_V2 = 25

OPEN_ACTION_MODEL_FILE = "open_action_model_v2.pkl"
FACING_BET_FOLD_CONTINUE_MODEL_FILE = "facing_bet_fold_continue_model_v2.pkl"
FACING_BET_CALL_RAISE_MODEL_FILE = "facing_bet_call_raise_model_v2.pkl"
FACING_RAISE_FOLD_CONTINUE_MODEL_FILE = "facing_raise_fold_continue_model_v2.pkl"
FACING_RAISE_CALL_RERAISE_MODEL_FILE = "facing_raise_call_reraise_model_v2.pkl"


@dataclass(slots=True)
class ActionTrainingRowV2:
    spot_id: str
    feature_version: str
    node: str
    action: str
    action_distribution: dict[str, float]
    labeling_mode: str
    features: dict[str, object]
    villain_type: str
    street: str
    scenario_id: str


@dataclass(slots=True)
class ActionTrainingResultV2:
    model_name: str
    trained: bool
    rows: int
    class_counts: dict[str, int]
    cv_folds: int
    cv_log_loss: float | None
    cv_balanced_accuracy: float | None
    cv_brier: float | None
    model_path: str | None
    note: str | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_output_dir() -> None:
    TRAINED_MODELS_DIR_V2.mkdir(parents=True, exist_ok=True)


def _save_pickle(path: Path, payload: dict[str, Any]) -> None:
    with path.open("wb") as f:
        pickle.dump(payload, f)


def _one_hot_distribution(action: str, legal_actions: list[str]) -> dict[str, float]:
    out = {a: 0.0 for a in legal_actions}
    out[action] = 1.0
    return out


def load_action_training_rows_v2(db: CalibrationDB | None = None) -> list[ActionTrainingRowV2]:
    db = db or CalibrationDB()
    repo = CalibrationRepository(db=db)
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT spot_id
            FROM spots
            WHERE is_labeled = 1
            ORDER BY created_at ASC
            """
        ).fetchall()

    out: list[ActionTrainingRowV2] = []
    for row in rows:
        spot_id = str(row["spot_id"])
        spot = repo.get_spot(spot_id)
        label = repo.get_latest_label_for_spot(spot_id)
        if spot is None or label is None:
            continue
        predictors_v3 = derive_predictors_v3(spot)
        features_v4 = build_v4_feature_dict(predictors_v3, node=spot.node)
        if label.labeling_mode == "distribution" and label.action_distribution is not None:
            action_distribution = {k: float(v) for k, v in label.action_distribution.items()}
        else:
            action_distribution = _one_hot_distribution(label.action, list(spot.legal_actions))
        out.append(
            ActionTrainingRowV2(
                spot_id=spot.spot_id,
                feature_version=str(features_v4.get("feature_version") or "v4"),
                node=spot.node,
                action=label.action,
                action_distribution=action_distribution,
                labeling_mode=str(label.labeling_mode),
                features=features_v4,
                villain_type=str(spot.villain_type),
                street=str(spot.street),
                scenario_id=str(spot.scenario_id),
            )
        )
    return out


def _build_dataframe(rows: list[ActionTrainingRowV2], *, node: str) -> tuple[pd.DataFrame, list[str]]:
    feature_dicts = []
    categorical_columns = set(categorical_columns_for_node_v4(node))
    for row in rows:
        payload: dict[str, object] = {}
        for col in feature_columns_for_node_v4(node):
            value = row.features.get(col)
            if isinstance(value, bool):
                value = int(value)
            if col in categorical_columns:
                payload[col] = "NA" if value is None else str(value)
            else:
                payload[col] = value
        feature_dicts.append(payload)
    frame = pd.DataFrame(feature_dicts, columns=feature_columns_for_node_v4(node))
    cat_cols = [col for col in categorical_columns_for_node_v4(node) if col in frame.columns]
    return frame, cat_cols


def _make_classifier_v2() -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="Logloss",
        auto_class_weights="Balanced",
        random_seed=RANDOM_SEED_V2,
        verbose=False,
        allow_writing_files=False,
    )


def _cv_binary_classifier(*, rows: list[ActionTrainingRowV2], node: str, y: list[str], positive_label: str) -> tuple[int, float, float, float]:
    X, cat_cols = _build_dataframe(rows, node=node)
    y_arr = np.array(y)
    counts = Counter(y)
    min_class_count = min(counts.values())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        raise ValueError("Need at least 2 examples in each class for CV.")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED_V2)
    fold_log_losses: list[float] = []
    fold_bal_accs: list[float] = []
    fold_briers: list[float] = []
    for train_idx, test_idx in splitter.split(X, y_arr):
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y_arr[train_idx]
        y_test = y_arr[test_idx]
        model = _make_classifier_v2()
        model.fit(X_train, y_train, cat_features=cat_cols)
        preds = np.asarray(model.predict(X_test)).reshape(-1)
        probs = np.asarray(model.predict_proba(X_test), dtype=float)
        classes = list(model.classes_)
        positive_index = classes.index(positive_label)
        positive_probs = probs[:, positive_index]
        fold_log_losses.append(float(log_loss(y_test, probs, labels=classes)))
        fold_bal_accs.append(float(balanced_accuracy_score(y_test, preds)))
        y_test_binary = np.array([1 if value == positive_label else 0 for value in y_test], dtype=float)
        fold_briers.append(float(brier_score_loss(y_test_binary, positive_probs)))
    return n_splits, float(np.mean(fold_log_losses)), float(np.mean(fold_bal_accs)), float(np.mean(fold_briers))


def _fit_and_save_binary_classifier(*, model_name: str, artifact_filename: str, rows: list[ActionTrainingRowV2], node: str, y: list[str], positive_label: str, cv_folds: int, cv_log_loss_value: float, cv_balanced_accuracy_value: float, cv_brier_value: float) -> ActionTrainingResultV2:
    X, cat_cols = _build_dataframe(rows, node=node)
    model = _make_classifier_v2()
    model.fit(X, np.array(y), cat_features=cat_cols)
    _ensure_output_dir()
    model_path = TRAINED_MODELS_DIR_V2 / artifact_filename
    _save_pickle(
        model_path,
        {
            "model_type": "binary_classifier_v2",
            "model_name": model_name,
            "trained_at": _utc_now_iso(),
            "node": node,
            "feature_columns": list(X.columns),
            "categorical_feature_columns": list(cat_cols),
            "positive_label": positive_label,
            "classes": list(model.classes_),
            "row_count": len(rows),
            "class_counts": dict(Counter(y)),
            "feature_versions": dict(Counter(row.feature_version for row in rows)),
            "cv_folds": cv_folds,
            "cv_log_loss": cv_log_loss_value,
            "cv_balanced_accuracy": cv_balanced_accuracy_value,
            "cv_brier": cv_brier_value,
            "feature_space": "v4_action_features",
            "model": model,
        },
    )
    return ActionTrainingResultV2(
        model_name=model_name,
        trained=True,
        rows=len(rows),
        class_counts=dict(Counter(y)),
        cv_folds=cv_folds,
        cv_log_loss=cv_log_loss_value,
        cv_balanced_accuracy=cv_balanced_accuracy_value,
        cv_brier=cv_brier_value,
        model_path=str(model_path),
        note="V2 clone of V1: CatBoost hierarchical classifiers on all labels, but using V4 feature prioritization.",
    )


def _train_binary_action_model(*, model_name: str, artifact_filename: str, node: str, selected_rows: list[ActionTrainingRowV2], y: list[str], positive_label: str) -> ActionTrainingResultV2:
    if len(selected_rows) < MIN_ACTION_ROWS_V2:
        return ActionTrainingResultV2(model_name, False, len(selected_rows), dict(Counter(y)), 0, None, None, None, None, f"Need at least {MIN_ACTION_ROWS_V2} rows to train this action model.")
    class_counts = Counter(y)
    if len(class_counts) < 2:
        return ActionTrainingResultV2(model_name, False, len(selected_rows), dict(class_counts), 0, None, None, None, None, "Need at least 2 distinct classes to train this action model.")
    if min(class_counts.values()) < 2:
        return ActionTrainingResultV2(model_name, False, len(selected_rows), dict(class_counts), 0, None, None, None, None, "Need at least 2 rows in each class for CV training.")
    cv_folds, cv_ll, cv_bal_acc, cv_brier = _cv_binary_classifier(rows=selected_rows, node=node, y=y, positive_label=positive_label)
    return _fit_and_save_binary_classifier(
        model_name=model_name,
        artifact_filename=artifact_filename,
        rows=selected_rows,
        node=node,
        y=y,
        positive_label=positive_label,
        cv_folds=cv_folds,
        cv_log_loss_value=cv_ll,
        cv_balanced_accuracy_value=cv_bal_acc,
        cv_brier_value=cv_brier,
    )


def train_open_action_model_v2(rows: list[ActionTrainingRowV2]) -> ActionTrainingResultV2:
    selected_rows = [row for row in rows if row.node == "open_action"]
    y = [row.action for row in selected_rows]
    return _train_binary_action_model(
        model_name="open_action_model_v2",
        artifact_filename=OPEN_ACTION_MODEL_FILE,
        node="open_action",
        selected_rows=selected_rows,
        y=y,
        positive_label="b",
    )


def train_facing_bet_fold_continue_model_v2(rows: list[ActionTrainingRowV2]) -> ActionTrainingResultV2:
    selected_rows = [row for row in rows if row.node == "facing_bet"]
    y = ["f" if row.action == "f" else "continue" for row in selected_rows]
    return _train_binary_action_model(
        model_name="facing_bet_fold_continue_model_v2",
        artifact_filename=FACING_BET_FOLD_CONTINUE_MODEL_FILE,
        node="facing_bet",
        selected_rows=selected_rows,
        y=y,
        positive_label="continue",
    )


def train_facing_bet_call_raise_model_v2(rows: list[ActionTrainingRowV2]) -> ActionTrainingResultV2:
    selected_rows = [row for row in rows if row.node == "facing_bet" and row.action in {"c", "r"}]
    y = [row.action for row in selected_rows]
    return _train_binary_action_model(
        model_name="facing_bet_call_raise_model_v2",
        artifact_filename=FACING_BET_CALL_RAISE_MODEL_FILE,
        node="facing_bet",
        selected_rows=selected_rows,
        y=y,
        positive_label="r",
    )


def train_facing_raise_fold_continue_model_v2(rows: list[ActionTrainingRowV2]) -> ActionTrainingResultV2:
    selected_rows = [row for row in rows if row.node == "facing_raise"]
    y = ["f" if row.action == "f" else "continue" for row in selected_rows]
    return _train_binary_action_model(
        model_name="facing_raise_fold_continue_model_v2",
        artifact_filename=FACING_RAISE_FOLD_CONTINUE_MODEL_FILE,
        node="facing_raise",
        selected_rows=selected_rows,
        y=y,
        positive_label="continue",
    )


def train_facing_raise_call_reraise_model_v2(rows: list[ActionTrainingRowV2]) -> ActionTrainingResultV2:
    selected_rows = [row for row in rows if row.node == "facing_raise" and row.action in {"c", "r"}]
    y = [row.action for row in selected_rows]
    return _train_binary_action_model(
        model_name="facing_raise_call_reraise_model_v2",
        artifact_filename=FACING_RAISE_CALL_RERAISE_MODEL_FILE,
        node="facing_raise",
        selected_rows=selected_rows,
        y=y,
        positive_label="r",
    )


def train_all_models_v2(db: CalibrationDB | None = None) -> dict[str, Any]:
    db = db or CalibrationDB()
    rows = load_action_training_rows_v2(db=db)
    action_results = [
        train_open_action_model_v2(rows),
        train_facing_bet_fold_continue_model_v2(rows),
        train_facing_bet_call_raise_model_v2(rows),
        train_facing_raise_fold_continue_model_v2(rows),
        train_facing_raise_call_reraise_model_v2(rows),
    ]
    summary = {
        "trained_at": _utc_now_iso(),
        "db_path": str(db.db_path),
        "all_labeled_rows": len(rows),
        "distribution_rows": int(sum(1 for row in rows if row.labeling_mode == "distribution")),
        "hard_rows": int(sum(1 for row in rows if row.labeling_mode != "distribution")),
        "feature_versions": dict(Counter(row.feature_version for row in rows)),
        "node_counts": dict(Counter(row.node for row in rows)),
        "villain_counts": dict(Counter(row.villain_type for row in rows)),
        "action_counts": dict(Counter(row.action for row in rows)),
        "notes": [
            "V2 now clones V1 training structure: all labeled rows, hard-label targets, hierarchical CatBoost classifiers.",
            "The only intentional differences vs V1 are: (1) V4 action features, and (2) weighted random final action selection from predicted probabilities.",
            "V2 continues to reuse the shared V1 sizing stack.",
        ],
        "action_results": [asdict(result) for result in action_results],
    }
    _ensure_output_dir()
    TRAINING_SUMMARY_PATH_V2.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _fmt(value: object) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.4f}"
    except Exception:
        return str(value)


def main() -> None:
    summary = train_all_models_v2()
    print("=" * 72)
    print("Training Villain Calibration Models V2")
    print("=" * 72)
    print(f"db_path:               {summary['db_path']}")
    print(f"trained_at:            {summary['trained_at']}")
    print(f"all_labeled_rows:      {summary['all_labeled_rows']}")
    print(f"distribution_rows:     {summary['distribution_rows']}")
    print(f"hard_rows:             {summary['hard_rows']}")
    print(f"feature_versions:      {summary['feature_versions']}")
    print(f"node_counts:           {summary['node_counts']}")
    print(f"villain_counts:        {summary['villain_counts']}")
    print(f"action_counts:         {summary['action_counts']}")
    print()
    for note in summary["notes"]:
        print(f"- {note}")
    print()
    print("Action models:")
    for result in summary["action_results"]:
        print("-" * 72)
        print(f"model_name:            {result['model_name']}")
        print(f"trained:               {result['trained']}")
        print(f"rows:                  {result['rows']}")
        print(f"class_counts:          {result['class_counts']}")
        print(f"cv_folds:              {result['cv_folds']}")
        print(f"cv_log_loss:           {_fmt(result['cv_log_loss'])}")
        print(f"cv_balanced_accuracy:  {_fmt(result['cv_balanced_accuracy'])}")
        print(f"cv_brier:              {_fmt(result['cv_brier'])}")
        print(f"model_path:            {result['model_path']}")
        if result.get('note'):
            print(f"note:                  {result['note']}")
    print("=" * 72)
    print(f"Artifacts saved under: {TRAINED_MODELS_DIR_V2}")
    print("=" * 72)


if __name__ == "__main__":
    main()
