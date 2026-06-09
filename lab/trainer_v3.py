from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any, Iterable

from lab.db import CalibrationDB, from_json
from lab.features import FEATURE_VERSION, derive_predictors, flatten_predictors_for_model
from lab.trainer import _categorical_columns_for_node, _feature_columns_for_node
from lab.schemas import ActionLabel, FacingAction, GeneratedSpot, PriorActionEvent

try:
    import numpy as np
    import pandas as pd
    from catboost import CatBoostRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.model_selection import KFold
except ImportError as exc:
    raise ImportError(
        "lab/trainer_v3.py requires pandas, numpy, scikit-learn, and catboost."
    ) from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINED_MODELS_DIR_V3 = PROJECT_ROOT / "data" / "trained_models_v3"
TRAINING_SUMMARY_PATH_V3 = TRAINED_MODELS_DIR_V3 / "training_summary_v3.json"

RANDOM_SEED_V3 = 42
MIN_ACTION_ROWS_V3 = 40
HARD_LABEL_WEIGHT_V3 = 0.90
DISTRIBUTION_LABEL_WEIGHT_V3 = 1.35

OPEN_ACTION_PROB_MODEL_FILE = "open_action_prob_model_v3.pkl"
FACING_BET_CONTINUE_MODEL_FILE = "facing_bet_continue_prob_model_v3.pkl"
FACING_BET_RAISE_GIVEN_CONTINUE_MODEL_FILE = "facing_bet_raise_given_continue_prob_model_v3.pkl"
FACING_RAISE_CONTINUE_MODEL_FILE = "facing_raise_continue_prob_model_v3.pkl"
FACING_RAISE_RERAISE_GIVEN_CONTINUE_MODEL_FILE = "facing_raise_reraise_given_continue_prob_model_v3.pkl"

PRIOR_MIN_SUPPORT_V3 = 4


@dataclass(slots=True)
class RawTrainingRowV3:
    spot_id: str
    node: str
    legal_actions: tuple[str, ...]
    features: dict[str, object]
    action_distribution: dict[str, float]
    action: str
    villain_type: str
    street: str
    scenario_id: str
    labeling_mode: str
    is_distribution_label: bool


@dataclass(slots=True)
class PreparedTrainingRowV3:
    spot_id: str
    node: str
    legal_actions: tuple[str, ...]
    features: dict[str, object]
    target_distribution: dict[str, float]
    action: str
    villain_type: str
    street: str
    scenario_id: str
    labeling_mode: str
    is_distribution_label: bool
    sample_weight: float
    prior_key_used: str | None
    prior_support: int


@dataclass(slots=True)
class SoftActionTrainingResultV3:
    model_name: str
    trained: bool
    rows: int
    cv_folds: int
    cv_mae: float | None
    cv_rmse: float | None
    cv_weighted_mae: float | None
    target_name: str
    model_path: str | None
    note: str | None = None


@dataclass(slots=True)
class V3Summary:
    trained_at: str
    feature_version: str
    action_rows_all_labels: int
    action_rows_distribution_labels: int
    action_rows_hard_labels: int
    node_counts: dict[str, int]
    villain_counts: dict[str, int]
    action_model_results: list[dict[str, Any]]
    size_model_results: list[dict[str, Any]]
    target_strategy: str



def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()



def _ensure_output_dir() -> None:
    TRAINED_MODELS_DIR_V3.mkdir(parents=True, exist_ok=True)



def _save_pickle(path: Path, payload: dict[str, Any]) -> None:
    with path.open("wb") as f:
        pickle.dump(payload, f)



def _normalize_distribution(distribution: dict[str, float], legal_actions: Iterable[str]) -> dict[str, float]:
    legal = [str(a) for a in legal_actions]
    cleaned = {a: max(0.0, float(distribution.get(a, 0.0))) for a in legal}
    total = float(sum(cleaned.values()))
    if total <= 0.0:
        return {a: 1.0 / len(legal) for a in legal}
    return {a: cleaned[a] / total for a in legal}



def _top_gap(distribution: dict[str, float]) -> float:
    ordered = sorted((float(v) for v in distribution.values()), reverse=True)
    if len(ordered) < 2:
        return 1.0
    return float(max(0.0, ordered[0] - ordered[1]))



def _blend_onehot_with_prior(
    *,
    action: str,
    legal_actions: Iterable[str],
    prior_distribution: dict[str, float] | None,
    prior_support: int,
) -> dict[str, float]:
    legal = [str(a) for a in legal_actions]
    onehot = {a: 1.0 if a == action else 0.0 for a in legal}
    if prior_distribution is None:
        smoothing = 0.08 if len(legal) == 2 else 0.12
        n_other = max(1, len(legal) - 1)
        fallback = {
            a: (1.0 - smoothing) if a == action else smoothing / n_other
            for a in legal
        }
        return _normalize_distribution(fallback, legal)

    if prior_support >= 25:
        alpha = 0.70
    elif prior_support >= 12:
        alpha = 0.78
    elif prior_support >= 6:
        alpha = 0.84
    else:
        alpha = 0.90

    blended = {
        a: alpha * onehot[a] + (1.0 - alpha) * float(prior_distribution.get(a, 0.0))
        for a in legal
    }
    return _normalize_distribution(blended, legal)


@dataclass(slots=True)
class _PriorAggregate:
    count: int
    mean_distribution: dict[str, float]
    key_name: str


class ActionPriorBookV3:
    def __init__(self, distribution_rows: list[RawTrainingRowV3]) -> None:
        self._rows = list(distribution_rows)
        self._stats: dict[tuple[str, ...], dict[str, Any]] = defaultdict(dict)
        for row in self._rows:
            for key_name, key in self._keys_for_row(row):
                bucket = self._stats.setdefault(key, {"count": 0, "sum": defaultdict(float), "key_name": key_name})
                bucket["count"] += 1
                for action, prob in row.action_distribution.items():
                    bucket["sum"][action] += float(prob)

    @staticmethod
    def _keys_for_values(
        *,
        node: str,
        villain_type: str,
        street: str,
        scenario_id: str,
        action: str,
    ) -> list[tuple[str, tuple[str, ...]]]:
        return [
            ("node_villain_street_scenario_action", (node, villain_type, street, scenario_id, action)),
            ("node_villain_street_action", (node, villain_type, street, action)),
            ("node_villain_action", (node, villain_type, action)),
            ("node_street_action", (node, street, action)),
            ("node_action", (node, action)),
        ]

    @classmethod
    def _keys_for_row(cls, row: RawTrainingRowV3) -> list[tuple[str, tuple[str, ...]]]:
        return cls._keys_for_values(
            node=row.node,
            villain_type=row.villain_type,
            street=row.street,
            scenario_id=row.scenario_id,
            action=row.action,
        )

    def resolve(self, row: RawTrainingRowV3) -> _PriorAggregate | None:
        for key_name, key in self._keys_for_row(row):
            bucket = self._stats.get(key)
            if not bucket:
                continue
            count = int(bucket["count"])
            if count < PRIOR_MIN_SUPPORT_V3 and key_name != "node_action":
                continue
            mean_distribution = {
                action: float(total) / float(count)
                for action, total in bucket["sum"].items()
            }
            return _PriorAggregate(
                count=count,
                mean_distribution=_normalize_distribution(mean_distribution, row.legal_actions),
                key_name=key_name,
            )
        return None



def _bool_to_int(value: object) -> object:
    return int(value) if isinstance(value, bool) else value



def _row_to_spot_and_label(raw_spot_json: str, label_json: str) -> tuple[GeneratedSpot, ActionLabel]:
    spot_payload = from_json(raw_spot_json)
    prior_actions = [PriorActionEvent(**p) for p in spot_payload["prior_actions"]]
    facing_action = FacingAction(**spot_payload["facing_action"])
    spot = GeneratedSpot(
        spot_id=spot_payload["spot_id"],
        created_at=spot_payload["created_at"],
        villain_type=spot_payload["villain_type"],
        scenario_id=spot_payload["scenario_id"],
        scenario_name=spot_payload["scenario_name"],
        hero_position=spot_payload["hero_position"],
        villain_position=spot_payload["villain_position"],
        villain_is_ip=bool(spot_payload["villain_is_ip"]),
        hero_is_aggressor_preflop=bool(spot_payload["hero_is_aggressor_preflop"]),
        street=spot_payload["street"],
        node=spot_payload["node"],
        open_action_type=spot_payload["open_action_type"],
        pot_size=float(spot_payload["pot_size"]),
        effective_stack_size=float(spot_payload["effective_stack_size"]),
        board=list(spot_payload["board"]),
        villain_hand=list(spot_payload["villain_hand"]),
        prior_actions=prior_actions,
        facing_action=facing_action,
        legal_actions=list(spot_payload["legal_actions"]),
    )
    label_payload = from_json(label_json)
    label = ActionLabel(
        label_id=label_payload["label_id"],
        spot_id=label_payload["spot_id"],
        created_at=label_payload["created_at"],
        action=label_payload["action"],
        size=label_payload["size"],
        note=label_payload.get("note"),
        action_distribution=dict(label_payload.get("action_distribution") or {}),
        labeling_mode=label_payload.get("labeling_mode", "hard"),
    )
    return spot, label



def load_raw_training_rows_v3(db: CalibrationDB | None = None) -> list[RawTrainingRowV3]:
    db = db or CalibrationDB()
    db.initialize()
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT s.raw_spot_json, l.label_json
            FROM spots s
            JOIN labels l ON l.spot_id = s.spot_id
            WHERE s.is_labeled = 1
              AND l.created_at = (
                SELECT MAX(l2.created_at)
                FROM labels l2
                WHERE l2.spot_id = s.spot_id
              )
            ORDER BY s.created_at ASC
            """
        ).fetchall()

    out: list[RawTrainingRowV3] = []
    for row in rows:
        spot, label = _row_to_spot_and_label(str(row["raw_spot_json"]), str(row["label_json"]))
        raw_features = flatten_predictors_for_model(derive_predictors(spot))
        legal_actions = tuple(str(a) for a in spot.legal_actions)
        out.append(
            RawTrainingRowV3(
                spot_id=spot.spot_id,
                node=spot.node,
                legal_actions=legal_actions,
                features=raw_features,
                action_distribution=_normalize_distribution(dict(label.action_distribution), legal_actions),
                action=label.action,
                villain_type=spot.villain_type,
                street=spot.street,
                scenario_id=spot.scenario_id,
                labeling_mode=label.labeling_mode,
                is_distribution_label=(label.labeling_mode == "distribution"),
            )
        )
    return out



def prepare_training_rows_v3(raw_rows: list[RawTrainingRowV3]) -> list[PreparedTrainingRowV3]:
    prior_book = ActionPriorBookV3([r for r in raw_rows if r.is_distribution_label])
    prepared: list[PreparedTrainingRowV3] = []
    for row in raw_rows:
        prior = None if row.is_distribution_label else prior_book.resolve(row)
        if row.is_distribution_label:
            target_distribution = dict(row.action_distribution)
            prior_key_used = None
            prior_support = 0
            base_weight = DISTRIBUTION_LABEL_WEIGHT_V3
        else:
            prior_key_used = None if prior is None else prior.key_name
            prior_support = 0 if prior is None else int(prior.count)
            target_distribution = _blend_onehot_with_prior(
                action=row.action,
                legal_actions=row.legal_actions,
                prior_distribution=None if prior is None else prior.mean_distribution,
                prior_support=prior_support,
            )
            base_weight = HARD_LABEL_WEIGHT_V3

        target_gap = _top_gap(target_distribution)
        support_bonus = 1.0
        if not row.is_distribution_label:
            support_bonus += min(0.15, 0.01 * float(prior_support))
        sample_weight = float(base_weight * (1.0 + 0.30 * target_gap) * support_bonus)

        prepared.append(
            PreparedTrainingRowV3(
                spot_id=row.spot_id,
                node=row.node,
                legal_actions=row.legal_actions,
                features=dict(row.features),
                target_distribution=target_distribution,
                action=row.action,
                villain_type=row.villain_type,
                street=row.street,
                scenario_id=row.scenario_id,
                labeling_mode=row.labeling_mode,
                is_distribution_label=row.is_distribution_label,
                sample_weight=sample_weight,
                prior_key_used=prior_key_used,
                prior_support=prior_support,
            )
        )
    return prepared



def load_training_rows_v3(db: CalibrationDB | None = None, *, distribution_only: bool = False) -> list[PreparedTrainingRowV3]:
    raw = load_raw_training_rows_v3(db=db)
    prepared = prepare_training_rows_v3(raw)
    if distribution_only:
        return [r for r in prepared if r.is_distribution_label]
    return prepared



def _build_dataframe(rows: list[PreparedTrainingRowV3], *, node: str) -> tuple[pd.DataFrame, list[str]]:
    feature_columns = _feature_columns_for_node(node)
    categorical_columns = _categorical_columns_for_node(node)
    payloads: list[dict[str, object]] = []
    for row in rows:
        entry: dict[str, object] = {}
        for col in feature_columns:
            value = _bool_to_int(row.features.get(col))
            if col in categorical_columns:
                entry[col] = "NA" if value is None else str(value)
            else:
                entry[col] = 0.0 if value is None else value
        payloads.append(entry)
    return pd.DataFrame(payloads, columns=feature_columns), list(categorical_columns)



def _make_regressor_v3() -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=350,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=RANDOM_SEED_V3,
        verbose=False,
        allow_writing_files=False,
        l2_leaf_reg=8.0,
        min_data_in_leaf=8,
    )



def _clip_prob(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))



def _stage2_rows(rows: list[PreparedTrainingRowV3], *, node: str) -> list[PreparedTrainingRowV3]:
    out: list[PreparedTrainingRowV3] = []
    for row in rows:
        cont = float(row.target_distribution.get("c", 0.0) + row.target_distribution.get("r", 0.0))
        if row.is_distribution_label:
            if cont >= 0.05:
                out.append(row)
        else:
            if row.action in {"c", "r"}:
                out.append(row)
    return out



def _target_for_model(row: PreparedTrainingRowV3, *, model_name: str) -> float:
    if model_name == "open_action_prob_model_v3":
        return float(row.target_distribution.get("b", 0.0))
    if model_name == "facing_bet_continue_prob_model_v3":
        return float(row.target_distribution.get("c", 0.0) + row.target_distribution.get("r", 0.0))
    if model_name == "facing_bet_raise_given_continue_prob_model_v3":
        cont = float(row.target_distribution.get("c", 0.0) + row.target_distribution.get("r", 0.0))
        return 0.0 if cont <= 1e-9 else float(row.target_distribution.get("r", 0.0) / cont)
    if model_name == "facing_raise_continue_prob_model_v3":
        return float(row.target_distribution.get("c", 0.0) + row.target_distribution.get("r", 0.0))
    if model_name == "facing_raise_reraise_given_continue_prob_model_v3":
        cont = float(row.target_distribution.get("c", 0.0) + row.target_distribution.get("r", 0.0))
        return 0.0 if cont <= 1e-9 else float(row.target_distribution.get("r", 0.0) / cont)
    raise KeyError(f"Unknown model_name: {model_name}")



def _train_soft_regressor(
    *,
    model_name: str,
    artifact_filename: str,
    node: str,
    rows: list[PreparedTrainingRowV3],
    target_name: str,
    note: str,
) -> SoftActionTrainingResultV3:
    if len(rows) < MIN_ACTION_ROWS_V3:
        return SoftActionTrainingResultV3(
            model_name=model_name,
            trained=False,
            rows=len(rows),
            cv_folds=0,
            cv_mae=None,
            cv_rmse=None,
            cv_weighted_mae=None,
            target_name=target_name,
            model_path=None,
            note=f"Need at least {MIN_ACTION_ROWS_V3} rows to train this action model.",
        )

    X, cat_cols = _build_dataframe(rows, node=node)
    y = np.asarray([_target_for_model(r, model_name=model_name) for r in rows], dtype=float)
    sample_weight = np.asarray([r.sample_weight for r in rows], dtype=float)

    n_splits = min(5, len(rows))
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED_V3)
    maes: list[float] = []
    rmses: list[float] = []
    wmaes: list[float] = []

    for train_idx, test_idx in splitter.split(X):
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y[train_idx]
        y_test = y[test_idx]
        w_train = sample_weight[train_idx]
        w_test = sample_weight[test_idx]

        model = _make_regressor_v3()
        model.fit(X_train, y_train, sample_weight=w_train, cat_features=cat_cols)
        pred = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        pred = np.clip(pred, 0.0, 1.0)
        maes.append(float(mean_absolute_error(y_test, pred)))
        rmses.append(float(np.sqrt(mean_squared_error(y_test, pred))))
        wmaes.append(float(np.average(np.abs(y_test - pred), weights=w_test)))

    final_model = _make_regressor_v3()
    final_model.fit(X, y, sample_weight=sample_weight, cat_features=cat_cols)

    _ensure_output_dir()
    model_path = TRAINED_MODELS_DIR_V3 / artifact_filename
    _save_pickle(
        model_path,
        {
            "model_type": "soft_regressor",
            "model_name": model_name,
            "trained_at": _utc_now_iso(),
            "node": node,
            "feature_version": FEATURE_VERSION,
            "feature_columns": list(X.columns),
            "categorical_feature_columns": list(cat_cols),
            "row_count": int(len(rows)),
            "distribution_label_rows": int(sum(1 for r in rows if r.is_distribution_label)),
            "hard_label_rows": int(sum(1 for r in rows if not r.is_distribution_label)),
            "target_name": target_name,
            "target_strategy": "distribution labels as-entered + prior-softened hard labels using all labeled rows",
            "predictor_framework": "lab/features.py flattened predictor set (same framework as v1)",
            "sample_weight_strategy": "distribution rows weighted above hard rows; confidence and prior-support bonuses applied",
            "cv_folds": n_splits,
            "cv_mae": float(np.mean(maes)),
            "cv_rmse": float(np.mean(rmses)),
            "cv_weighted_mae": float(np.mean(wmaes)),
            "model": final_model,
        },
    )

    return SoftActionTrainingResultV3(
        model_name=model_name,
        trained=True,
        rows=len(rows),
        cv_folds=n_splits,
        cv_mae=float(np.mean(maes)),
        cv_rmse=float(np.mean(rmses)),
        cv_weighted_mae=float(np.mean(wmaes)),
        target_name=target_name,
        model_path=str(model_path),
        note=note,
    )



def train_all_models_v3(db: CalibrationDB | None = None) -> dict[str, Any]:
    rows = load_training_rows_v3(db=db or CalibrationDB(), distribution_only=False)
    oa_rows = [r for r in rows if r.node == "open_action"]
    fb_rows = [r for r in rows if r.node == "facing_bet"]
    fr_rows = [r for r in rows if r.node == "facing_raise"]

    action_results = [
        _train_soft_regressor(
            model_name="open_action_prob_model_v3",
            artifact_filename=OPEN_ACTION_PROB_MODEL_FILE,
            node="open_action",
            rows=oa_rows,
            target_name="p_b",
            note="V3 uses CatBoost soft regression, all labels, and the same flattened predictor framework as v1 (lab/features.py).",
        ),
        _train_soft_regressor(
            model_name="facing_bet_continue_prob_model_v3",
            artifact_filename=FACING_BET_CONTINUE_MODEL_FILE,
            node="facing_bet",
            rows=fb_rows,
            target_name="p_continue",
            note="Stage 1 continue probability using all labels and the v1 predictor framework.",
        ),
        _train_soft_regressor(
            model_name="facing_bet_raise_given_continue_prob_model_v3",
            artifact_filename=FACING_BET_RAISE_GIVEN_CONTINUE_MODEL_FILE,
            node="facing_bet",
            rows=_stage2_rows(fb_rows, node="facing_bet"),
            target_name="p_raise_given_continue",
            note="Stage 2 raise-given-continue with hard rows included when villain actually continued; predictors now match v1.",
        ),
        _train_soft_regressor(
            model_name="facing_raise_continue_prob_model_v3",
            artifact_filename=FACING_RAISE_CONTINUE_MODEL_FILE,
            node="facing_raise",
            rows=fr_rows,
            target_name="p_continue",
            note="Stage 1 continue probability using all labels and the v1 predictor framework.",
        ),
        _train_soft_regressor(
            model_name="facing_raise_reraise_given_continue_prob_model_v3",
            artifact_filename=FACING_RAISE_RERAISE_GIVEN_CONTINUE_MODEL_FILE,
            node="facing_raise",
            rows=_stage2_rows(fr_rows, node="facing_raise"),
            target_name="p_reraise_given_continue",
            note="Stage 2 reraise-given-continue with hard rows included when villain actually continued; predictors now match v1.",
        ),
    ]

    summary = V3Summary(
        trained_at=_utc_now_iso(),
        feature_version=FEATURE_VERSION,
        action_rows_all_labels=len(rows),
        action_rows_distribution_labels=int(sum(1 for r in rows if r.is_distribution_label)),
        action_rows_hard_labels=int(sum(1 for r in rows if not r.is_distribution_label)),
        node_counts=dict(Counter(r.node for r in rows)),
        villain_counts=dict(Counter(r.villain_type for r in rows)),
        action_model_results=[asdict(r) for r in action_results],
        size_model_results=[],
        target_strategy="All labels. Distribution rows use actual entered distributions. Hard rows are softened with hierarchical distribution priors before training. Predictors use the same flattened framework as v1 from lab/features.py.",
    )

    _ensure_output_dir()
    TRAINING_SUMMARY_PATH_V3.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return asdict(summary)
