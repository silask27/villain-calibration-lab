# File: lab/trainer.py
# Purpose: Build model-ready datasets from the calibration DB and train the
# current villain action / sizing models.
#
# Model plan:
# - 5 action models:
#     * open_action_model
#     * facing_bet_fold_continue_model
#     * facing_bet_call_raise_model
#     * facing_raise_fold_continue_model
#     * facing_raise_call_reraise_model
#
# - 2 size models:
#     * open_bet_size_model      (rows where node=open_action and label=b)
#       target = size_pct_pot
#     * raise_vs_bet_size_model  (rows where node=facing_bet and label=r)
#       target = raise_multiple_vs_facing
#
# Current design choices:
# - shared models across villains/scenarios, with villain_type and scenario_id
#   as predictors
# - action and sizing are trained separately
# - node-specific / hierarchical action modeling
# - CatBoost for both classification and regression
# - CV metrics are recorded, then the final model is fit on all available rows
#
# Output artifacts are saved into:
#   data/trained_models/

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any

from lab.db import CalibrationDB
from lab.features import flatten_predictors_for_model
from lab.repository import CalibrationRepository
from lab.sizing import apply_all_in_threshold
from lab.size_model_features import (
    build_size_feature_dict,
    categorical_columns_for_size_model,
    feature_columns_for_size_model,
    feature_weights_for_size_model,
)

try:
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier, CatBoostRegressor
    from sklearn.metrics import (
        balanced_accuracy_score,
        brier_score_loss,
        log_loss,
        mean_absolute_error,
        median_absolute_error,
    )
    from sklearn.model_selection import KFold, StratifiedKFold
except ImportError as exc:
    raise ImportError(
        "lab/trainer.py requires pandas, scikit-learn, and catboost. "
        "Install them in this project environment with: "
        "pip install pandas scikit-learn catboost"
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINED_MODELS_DIR = PROJECT_ROOT / "data" / "trained_models"
TRAINING_SUMMARY_PATH = TRAINED_MODELS_DIR / "training_summary.json"

RANDOM_SEED = 42
MIN_ACTION_ROWS = 25
MIN_SIZE_ROWS = 20

OPEN_ACTION_MODEL_FILE = "open_action_model.pkl"
FACING_BET_FOLD_CONTINUE_MODEL_FILE = "facing_bet_fold_continue_model.pkl"
FACING_BET_CALL_RAISE_MODEL_FILE = "facing_bet_call_raise_model.pkl"
FACING_RAISE_FOLD_CONTINUE_MODEL_FILE = "facing_raise_fold_continue_model.pkl"
FACING_RAISE_CALL_RERAISE_MODEL_FILE = "facing_raise_call_reraise_model.pkl"

OPEN_BET_SIZE_MODEL_FILE = "open_bet_size_model.pkl"
RAISE_VS_BET_SIZE_MODEL_FILE = "raise_vs_bet_size_model.pkl"
RERAISE_VS_RAISE_SIZE_MODEL_FILE = "reraise_vs_raise_size_model.pkl"

CATEGORICAL_FEATURE_COLUMNS = [
    "villain_type",
    "scenario_id",
    "street",
    "open_action_type",
    "hand_subgroup",
    "previous_action_summary",
    "current_aggressor",
    "previous_street_villain_last_action",
    "hero_prev_street_last_action_type",
    "board_high_card_bucket",
]

COMMON_FEATURE_COLUMNS = [
    "villain_type",
    "scenario_id",
    "street",
    "current_aggressor",
    "previous_street_villain_last_action",
    "villain_is_ip",
    "pot_size",
    "street_start_pot",
    "facing_pot_before_action",
    "effective_stack_size",
    "spr",
    "facing_size_raw",
    "facing_size_pct_pot",
    "facing_size_pct_stack",
    "facing_previous_bet_raw",
    "facing_raise_multiple",
    "hand_equity",
    "current_strength",
    "hand_subgroup",
    "previous_action_summary",
    "hero_prev_street_last_action_type",
    "hero_prev_street_last_aggressive_size_pct_pot",
    "hero_prev_street_total_investment_pct_pot",
    "hero_prev_street_called_raise",
    "previous_street_ended_aggressive",
    "opponent_perceived_strength",
    "board_high_card_bucket",
    "board_paired",
    "board_rainbow",
    "board_monotone",
    "board_two_tone",
    "board_flush_completed",
    "board_straight_completed",
    "board_connected",
    "vulnerability_score",
]


@dataclass(slots=True)
class TrainingRow:
    """
    One fully joined row used for model training.
    """
    spot_id: str
    feature_version: str
    node: str
    action: str
    size_raw: float | None
    size_pct_pot: float | None
    raise_multiple_vs_facing: float | None
    reraise_multiple_vs_facing: float | None
    features: dict[str, object]


@dataclass(slots=True)
class ActionTrainingResult:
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


@dataclass(slots=True)
class SizeTrainingResult:
    model_name: str
    trained: bool
    rows: int
    cv_folds: int
    cv_mae: float | None
    cv_median_ae: float | None
    target: str
    model_path: str | None
    note: str | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_output_dir() -> None:
    TRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def _save_pickle(path: Path, payload: dict[str, Any]) -> None:
    with path.open("wb") as f:
        pickle.dump(payload, f)


def _bool_to_int(value: object) -> object:
    if isinstance(value, bool):
        return int(value)
    return value


def _feature_columns_for_node(node: str) -> list[str]:
    """
    Use only the locked predictor set.
    open_action gets open_action_type; other node-specific models do not.
    """
    columns = list(COMMON_FEATURE_COLUMNS)
    if node == "open_action":
        columns.insert(3, "open_action_type")
    return columns


def _categorical_columns_for_node(node: str) -> list[str]:
    cols = list(CATEGORICAL_FEATURE_COLUMNS)
    if node != "open_action":
        cols = [col for col in cols if col != "open_action_type"]
    return cols


def _prepare_feature_dict_for_node(
    raw_features: dict[str, object],
    *,
    node: str,
) -> dict[str, object]:
    """
    Filter down to the exact model predictors and normalize value types.
    """
    selected_columns = _feature_columns_for_node(node)
    categorical_columns = set(_categorical_columns_for_node(node))

    out: dict[str, object] = {}
    for column in selected_columns:
        value = raw_features[column]
        value = _bool_to_int(value)

        if column in categorical_columns:
            out[column] = "NA" if value is None else str(value)
        else:
            out[column] = value

    return out


def _build_dataframe(
    rows: list[TrainingRow],
    *,
    node: str,
) -> tuple[pd.DataFrame, list[str]]:
    feature_dicts = [
        _prepare_feature_dict_for_node(row.features, node=node)
        for row in rows
    ]
    frame = pd.DataFrame(feature_dicts)
    categorical_columns = [col for col in _categorical_columns_for_node(node) if col in frame.columns]
    return frame, categorical_columns


def _build_size_dataframe(
    rows: list[TrainingRow],
    *,
    model_kind: str,
) -> tuple[pd.DataFrame, list[str]]:
    feature_columns = feature_columns_for_size_model(model_kind)
    categorical_columns = categorical_columns_for_size_model(model_kind)

    payloads: list[dict[str, object]] = []
    for row in rows:
        raw = build_size_feature_dict(row.features, model_kind)
        entry: dict[str, object] = {}
        for col in feature_columns:
            value = _bool_to_int(raw.get(col))
            if col in categorical_columns:
                entry[col] = "NA" if value is None else str(value)
            else:
                entry[col] = value
        payloads.append(entry)

    return pd.DataFrame(payloads, columns=feature_columns), categorical_columns


def _make_classifier() -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="Logloss",
        auto_class_weights="Balanced",
        random_seed=RANDOM_SEED,
        verbose=False,
        allow_writing_files=False,
    )


def _make_regressor(*, feature_weights: list[float] | None = None) -> CatBoostRegressor:
    kwargs: dict[str, object] = {}
    if feature_weights is not None:
        kwargs["feature_weights"] = feature_weights
    return CatBoostRegressor(
        iterations=350,
        depth=6,
        learning_rate=0.05,
        loss_function="MAE",
        eval_metric="MAE",
        random_seed=RANDOM_SEED,
        verbose=False,
        allow_writing_files=False,
        **kwargs,
    )


def load_training_rows(db: CalibrationDB | None = None) -> list[TrainingRow]:
    """
    Load labeled rows from SQLite and flatten them into model-ready rows.
    """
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

    out: list[TrainingRow] = []

    for row in rows:
        spot_id = str(row["spot_id"])

        spot = repo.get_spot(spot_id)
        predictors = repo.get_predictors(spot_id)
        label = repo.get_latest_label_for_spot(spot_id)

        if spot is None or predictors is None or label is None:
            continue

        flat_features = flatten_predictors_for_model(predictors)

        normalized_label_size = apply_all_in_threshold(label.size, spot.effective_stack_size)

        size_pct_pot: float | None = None
        if normalized_label_size is not None and float(flat_features["pot_size"]) > 0:
            size_pct_pot = float(normalized_label_size) / float(flat_features["pot_size"])

        raise_multiple_vs_facing: float | None = None
        reraise_multiple_vs_facing: float | None = None
        if (
            normalized_label_size is not None
            and spot.facing_action.amount is not None
            and float(spot.facing_action.amount) > 0
        ):
            multiple = float(normalized_label_size) / float(spot.facing_action.amount)
            if spot.node == "facing_bet":
                raise_multiple_vs_facing = multiple
            elif spot.node == "facing_raise":
                reraise_multiple_vs_facing = multiple

        out.append(
            TrainingRow(
                spot_id=spot.spot_id,
                feature_version=str(flat_features["feature_version"]),
                node=spot.node,
                action=label.action,
                size_raw=None if normalized_label_size is None else float(normalized_label_size),
                size_pct_pot=size_pct_pot,
                raise_multiple_vs_facing=raise_multiple_vs_facing,
                reraise_multiple_vs_facing=reraise_multiple_vs_facing,
                features=flat_features,
            )
        )

    return out


def _cv_binary_classifier(
    *,
    rows: list[TrainingRow],
    node: str,
    y: list[str],
    positive_label: str,
) -> tuple[int, float, float, float]:
    """
    Cross-validate one binary CatBoost classifier and return:
    (fold_count, avg_log_loss, avg_balanced_accuracy, avg_brier)
    """
    X, cat_cols = _build_dataframe(rows, node=node)
    y_arr = np.array(y)

    counts = Counter(y)
    min_class_count = min(counts.values())
    n_splits = min(5, min_class_count)

    if n_splits < 2:
        raise ValueError("Need at least 2 examples in each class for CV.")

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

    fold_log_losses: list[float] = []
    fold_bal_accs: list[float] = []
    fold_briers: list[float] = []

    for train_idx, test_idx in splitter.split(X, y_arr):
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y_arr[train_idx]
        y_test = y_arr[test_idx]

        model = _make_classifier()
        model.fit(X_train, y_train, cat_features=cat_cols)

        preds = np.asarray(model.predict(X_test)).reshape(-1)
        probs = np.asarray(model.predict_proba(X_test))

        classes = list(model.classes_)
        positive_index = classes.index(positive_label)
        positive_probs = probs[:, positive_index]

        fold_log_losses.append(float(log_loss(y_test, probs, labels=classes)))
        fold_bal_accs.append(float(balanced_accuracy_score(y_test, preds)))

        y_test_binary = np.array([1 if value == positive_label else 0 for value in y_test], dtype=float)
        fold_briers.append(float(brier_score_loss(y_test_binary, positive_probs)))

    return (
        n_splits,
        float(np.mean(fold_log_losses)),
        float(np.mean(fold_bal_accs)),
        float(np.mean(fold_briers)),
    )


def _fit_and_save_binary_classifier(
    *,
    model_name: str,
    artifact_filename: str,
    rows: list[TrainingRow],
    node: str,
    y: list[str],
    positive_label: str,
    cv_folds: int,
    cv_log_loss_value: float,
    cv_balanced_accuracy_value: float,
    cv_brier_value: float,
) -> ActionTrainingResult:
    X, cat_cols = _build_dataframe(rows, node=node)

    model = _make_classifier()
    model.fit(X, np.array(y), cat_features=cat_cols)

    _ensure_output_dir()
    model_path = TRAINED_MODELS_DIR / artifact_filename
    _save_pickle(
        model_path,
        {
            "model_type": "binary_classifier",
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
            "model": model,
        },
    )

    return ActionTrainingResult(
        model_name=model_name,
        trained=True,
        rows=len(rows),
        class_counts=dict(Counter(y)),
        cv_folds=cv_folds,
        cv_log_loss=cv_log_loss_value,
        cv_balanced_accuracy=cv_balanced_accuracy_value,
        cv_brier=cv_brier_value,
        model_path=str(model_path),
        note=None,
    )


def _train_binary_action_model(
    *,
    model_name: str,
    artifact_filename: str,
    node: str,
    selected_rows: list[TrainingRow],
    y: list[str],
    positive_label: str,
) -> ActionTrainingResult:
    if len(selected_rows) < MIN_ACTION_ROWS:
        return ActionTrainingResult(
            model_name=model_name,
            trained=False,
            rows=len(selected_rows),
            class_counts=dict(Counter(y)),
            cv_folds=0,
            cv_log_loss=None,
            cv_balanced_accuracy=None,
            cv_brier=None,
            model_path=None,
            note=f"Need at least {MIN_ACTION_ROWS} rows to train this action model.",
        )

    class_counts = Counter(y)
    if len(class_counts) < 2:
        return ActionTrainingResult(
            model_name=model_name,
            trained=False,
            rows=len(selected_rows),
            class_counts=dict(class_counts),
            cv_folds=0,
            cv_log_loss=None,
            cv_balanced_accuracy=None,
            cv_brier=None,
            model_path=None,
            note="Need at least 2 distinct classes to train this action model.",
        )

    if min(class_counts.values()) < 2:
        return ActionTrainingResult(
            model_name=model_name,
            trained=False,
            rows=len(selected_rows),
            class_counts=dict(class_counts),
            cv_folds=0,
            cv_log_loss=None,
            cv_balanced_accuracy=None,
            cv_brier=None,
            model_path=None,
            note="Need at least 2 rows in each class for CV training.",
        )

    cv_folds, cv_ll, cv_bal_acc, cv_brier = _cv_binary_classifier(
        rows=selected_rows,
        node=node,
        y=y,
        positive_label=positive_label,
    )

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


def train_open_action_model(rows: list[TrainingRow]) -> ActionTrainingResult:
    selected_rows = [row for row in rows if row.node == "open_action"]
    y = [row.action for row in selected_rows]
    return _train_binary_action_model(
        model_name="open_action_model",
        artifact_filename=OPEN_ACTION_MODEL_FILE,
        node="open_action",
        selected_rows=selected_rows,
        y=y,
        positive_label="b",
    )


def train_facing_bet_fold_continue_model(rows: list[TrainingRow]) -> ActionTrainingResult:
    selected_rows = [row for row in rows if row.node == "facing_bet"]
    y = ["f" if row.action == "f" else "continue" for row in selected_rows]
    return _train_binary_action_model(
        model_name="facing_bet_fold_continue_model",
        artifact_filename=FACING_BET_FOLD_CONTINUE_MODEL_FILE,
        node="facing_bet",
        selected_rows=selected_rows,
        y=y,
        positive_label="continue",
    )


def train_facing_bet_call_raise_model(rows: list[TrainingRow]) -> ActionTrainingResult:
    selected_rows = [
        row for row in rows
        if row.node == "facing_bet" and row.action in {"c", "r"}
    ]
    y = [row.action for row in selected_rows]
    return _train_binary_action_model(
        model_name="facing_bet_call_raise_model",
        artifact_filename=FACING_BET_CALL_RAISE_MODEL_FILE,
        node="facing_bet",
        selected_rows=selected_rows,
        y=y,
        positive_label="r",
    )


def train_facing_raise_fold_continue_model(rows: list[TrainingRow]) -> ActionTrainingResult:
    selected_rows = [row for row in rows if row.node == "facing_raise"]
    y = ["f" if row.action == "f" else "continue" for row in selected_rows]
    return _train_binary_action_model(
        model_name="facing_raise_fold_continue_model",
        artifact_filename=FACING_RAISE_FOLD_CONTINUE_MODEL_FILE,
        node="facing_raise",
        selected_rows=selected_rows,
        y=y,
        positive_label="continue",
    )


def train_facing_raise_call_reraise_model(rows: list[TrainingRow]) -> ActionTrainingResult:
    selected_rows = [
        row for row in rows
        if row.node == "facing_raise" and row.action in {"c", "r"}
    ]
    y = [row.action for row in selected_rows]
    return _train_binary_action_model(
        model_name="facing_raise_call_reraise_model",
        artifact_filename=FACING_RAISE_CALL_RERAISE_MODEL_FILE,
        node="facing_raise",
        selected_rows=selected_rows,
        y=y,
        positive_label="r",
    )


def _cv_regressor(
    *,
    rows: list[TrainingRow],
    target: list[float],
    model_kind: str,
) -> tuple[int, float, float]:
    X, cat_cols = _build_size_dataframe(rows, model_kind=model_kind)
    feature_weights = feature_weights_for_size_model(model_kind)
    y = np.array(target, dtype=float)

    n_splits = min(5, len(rows))
    if n_splits < 3:
        raise ValueError("Need at least 3 rows for regressor CV.")

    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

    fold_maes: list[float] = []
    fold_medaes: list[float] = []

    for train_idx, test_idx in splitter.split(X):
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y[train_idx]
        y_test = y[test_idx]

        model = _make_regressor(feature_weights=feature_weights)
        model.fit(X_train, y_train, cat_features=cat_cols)
        preds = np.asarray(model.predict(X_test), dtype=float).reshape(-1)

        fold_maes.append(float(mean_absolute_error(y_test, preds)))
        fold_medaes.append(float(median_absolute_error(y_test, preds)))

    return n_splits, float(np.mean(fold_maes)), float(np.mean(fold_medaes))


def _fit_and_save_regressor(
    *,
    model_name: str,
    artifact_filename: str,
    rows: list[TrainingRow],
    model_kind: str,
    target_name: str,
    target_values: list[float],
    cv_folds: int,
    cv_mae_value: float,
    cv_median_ae_value: float,
) -> SizeTrainingResult:
    X, cat_cols = _build_size_dataframe(rows, model_kind=model_kind)
    feature_weights = feature_weights_for_size_model(model_kind)

    model = _make_regressor(feature_weights=feature_weights)
    model.fit(X, np.array(target_values, dtype=float), cat_features=cat_cols)

    _ensure_output_dir()
    model_path = TRAINED_MODELS_DIR / artifact_filename
    _save_pickle(
        model_path,
        {
            "model_type": "regressor",
            "model_name": model_name,
            "trained_at": _utc_now_iso(),
            "target": target_name,
            "feature_columns": list(X.columns),
            "categorical_feature_columns": list(cat_cols),
            "row_count": len(rows),
            "feature_versions": dict(Counter(row.feature_version for row in rows)),
            "cv_folds": cv_folds,
            "cv_mae": cv_mae_value,
            "cv_median_ae": cv_median_ae_value,
            "feature_space": "size_model",
            "size_model_kind": model_kind,
            "feature_weights": feature_weights,
            "feature_importance": {col: float(val) for col, val in zip(list(X.columns), model.get_feature_importance())},
            "model": model,
        },
    )

    return SizeTrainingResult(
        model_name=model_name,
        trained=True,
        rows=len(rows),
        cv_folds=cv_folds,
        cv_mae=cv_mae_value,
        cv_median_ae=cv_median_ae_value,
        target=target_name,
        model_path=str(model_path),
        note="Shared size model trained on all labeled rows with villain-prioritized interactions.",
    )


def train_open_bet_size_model(rows: list[TrainingRow]) -> SizeTrainingResult:
    selected_rows = [
        row for row in rows
        if row.node == "open_action"
        and row.size_pct_pot is not None
    ]
    target_values = [float(row.size_pct_pot) for row in selected_rows]

    if len(selected_rows) < MIN_SIZE_ROWS:
        return SizeTrainingResult(
            model_name="open_bet_size_model",
            trained=False,
            rows=len(selected_rows),
            cv_folds=0,
            cv_mae=None,
            cv_median_ae=None,
            target="size_pct_pot",
            model_path=None,
            note=f"Need at least {MIN_SIZE_ROWS} rows to train this size model.",
        )

    cv_folds, cv_mae, cv_median_ae = _cv_regressor(
        rows=selected_rows,
        target=target_values,
        model_kind="open_bet",
    )

    return _fit_and_save_regressor(
        model_name="open_bet_size_model",
        artifact_filename=OPEN_BET_SIZE_MODEL_FILE,
        rows=selected_rows,
        model_kind="open_bet",
        target_name="size_pct_pot",
        target_values=target_values,
        cv_folds=cv_folds,
        cv_mae_value=cv_mae,
        cv_median_ae_value=cv_median_ae,
    )


def train_raise_vs_bet_size_model(rows: list[TrainingRow]) -> SizeTrainingResult:
    selected_rows = [
        row for row in rows
        if row.node == "facing_bet"
        and row.raise_multiple_vs_facing is not None
    ]
    target_values = [float(row.raise_multiple_vs_facing) for row in selected_rows]

    if len(selected_rows) < MIN_SIZE_ROWS:
        return SizeTrainingResult(
            model_name="raise_vs_bet_size_model",
            trained=False,
            rows=len(selected_rows),
            cv_folds=0,
            cv_mae=None,
            cv_median_ae=None,
            target="raise_multiple_vs_facing",
            model_path=None,
            note=f"Need at least {MIN_SIZE_ROWS} rows to train this size model.",
        )

    cv_folds, cv_mae, cv_median_ae = _cv_regressor(
        rows=selected_rows,
        target=target_values,
        model_kind="raise_vs_bet",
    )

    return _fit_and_save_regressor(
        model_name="raise_vs_bet_size_model",
        artifact_filename=RAISE_VS_BET_SIZE_MODEL_FILE,
        rows=selected_rows,
        model_kind="raise_vs_bet",
        target_name="raise_multiple_vs_facing",
        target_values=target_values,
        cv_folds=cv_folds,
        cv_mae_value=cv_mae,
        cv_median_ae_value=cv_median_ae,
    )




def train_reraise_vs_raise_size_model(rows: list[TrainingRow]) -> SizeTrainingResult:
    selected_rows = [
        row for row in rows
        if row.node == "facing_raise"
        and row.reraise_multiple_vs_facing is not None
    ]
    target_values = [float(row.reraise_multiple_vs_facing) for row in selected_rows]

    if len(selected_rows) < MIN_SIZE_ROWS:
        return SizeTrainingResult(
            model_name="reraise_vs_raise_size_model",
            trained=False,
            rows=len(selected_rows),
            cv_folds=0,
            cv_mae=None,
            cv_median_ae=None,
            target="reraise_multiple_vs_facing",
            model_path=None,
            note=f"Need at least {MIN_SIZE_ROWS} rows to train this size model.",
        )

    cv_folds, cv_mae, cv_median_ae = _cv_regressor(
        rows=selected_rows,
        target=target_values,
        model_kind="reraise_vs_raise",
    )

    return _fit_and_save_regressor(
        model_name="reraise_vs_raise_size_model",
        artifact_filename=RERAISE_VS_RAISE_SIZE_MODEL_FILE,
        rows=selected_rows,
        model_kind="reraise_vs_raise",
        target_name="reraise_multiple_vs_facing",
        target_values=target_values,
        cv_folds=cv_folds,
        cv_mae_value=cv_mae,
        cv_median_ae_value=cv_median_ae,
    )

def train_all_models(db: CalibrationDB | None = None) -> dict[str, Any]:
    """
    Train all current action and sizing models from the saved dataset.
    """
    db = db or CalibrationDB()
    rows = load_training_rows(db=db)

    action_results = [
        train_open_action_model(rows),
        train_facing_bet_fold_continue_model(rows),
        train_facing_bet_call_raise_model(rows),
        train_facing_raise_fold_continue_model(rows),
        train_facing_raise_call_reraise_model(rows),
    ]

    size_results = [
        train_open_bet_size_model(rows),
        train_raise_vs_bet_size_model(rows),
        train_reraise_vs_raise_size_model(rows),
    ]

    summary = {
        "trained_at": _utc_now_iso(),
        "db_path": str(db.db_path),
        "total_labeled_rows": len(rows),
        "feature_version_counts": dict(Counter(row.feature_version for row in rows)),
        "node_counts": dict(Counter(row.node for row in rows)),
        "action_counts": dict(Counter(row.action for row in rows)),
        "action_model_results": [asdict(result) for result in action_results],
        "size_model_results": [asdict(result) for result in size_results],
        "models_not_trained_yet": [],
    }

    _ensure_output_dir()
    with TRAINING_SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
