"""Baseline persona -> plant preference model, using the original structured
variables (age, personality traits, motivation_type, etc.) as input — NOT
persona_text embeddings. This is the first of two planned comparisons
(사용자 확정, 2026-08-25: "구조화 변수부터, 나중에 임베딩과 비교").

X: structured variables from archetype_instances_env6000.csv (numeric as-is,
   categoricals one-hot/multi-hot encoded).
y: score_* (10 candidates' 1-10 preference scores) from
   persona_plant_preferences_final.csv — multi-output regression. Predicted
   ranking = sorted predicted scores; compared against the model-stated
   rank_1/top1 labels for ranking metrics.

Split: uses the 'split' column already assigned by split_dataset.py
(instance_id-level train/val/test, no leakage). Model selection happens on
val; test is held out for the final comparison once both X variants (this
script and the future embedding version) exist.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

import config
from generate_plant_preferences import CANDIDATE_PLANTS

STRUCTURED_PATH = Path("data/outputs/instances/archetype_instances_env6000.csv")
FINAL_PATH = Path("data/outputs/plant_preferences/persona_plant_preferences_final.csv")

CANDIDATE_NAMES = [kor for kor, *_ in CANDIDATE_PLANTS]
SCORE_COLS = [f"score_{name}" for name in CANDIDATE_NAMES]

NUMERIC_COLS = [
    "garden_level", "management_hours", "plant_knowledge", "conscientiousness",
    "openness", "agreeableness", "nature_relatedness", "self_efficacy",
    "plant_attitudes", "neuroticism_R", "income_education", "age",
    "regularity_tau", "self_report_regularity", "interest_total_score",
]
LIGHT_ORDER = {
    "낮은 광도(300~800 Lux)": 0,
    "중간 광도(800~1,500 Lux)": 1,
    "높은 광도(1,500~10,000 Lux)": 2,
}
MOTIVATION_CATEGORIES = ["치유", "미적", "성취", "즐거움"]


def load_joined_rows() -> list[dict]:
    """Join structured features (env6000) with targets+split (final dataset) on env_id."""
    with open(STRUCTURED_PATH, encoding="utf-8-sig") as f:
        structured_by_id = {r["env_id"]: r for r in csv.DictReader(f)}
    with open(FINAL_PATH, encoding="utf-8-sig") as f:
        final_rows = list(csv.DictReader(f))

    joined = []
    for row in final_rows:
        s = structured_by_id.get(row["env_id"])
        if s is None:
            continue
        if any(not row[c].strip() for c in SCORE_COLS):
            continue  # partial rows (some scores missing) — exclude from modeling
        joined.append({**s, **row})
    return joined


def build_feature_vector(row: dict) -> list[float]:
    """Encode one row's structured variables into a numeric feature vector.
    Numeric fields pass through; categoricals are one-hot/multi-hot/ordinal."""
    feats = [float(row[c]) for c in NUMERIC_COLS]
    feats.append(1.0 if row["gender"] == "m" else 0.0)
    feats.append(1.0 if row["dog_owner"] == "있음" else 0.0)
    feats.append(float(LIGHT_ORDER[row["light_level"]]))
    for cat in ["아파트", "단독주택", "기타"]:
        feats.append(1.0 if row["housing_type"] == cat else 0.0)
    for cat in ["day_present", "commuter", "flexible"]:
        feats.append(1.0 if row["occupation_type"] == cat else 0.0)
    for cat in ["low", "mid", "high", "none", "unknown"]:
        feats.append(1.0 if row["mortality_rate"] == cat else 0.0)
    motivations = {m.strip() for m in row["motivation_type"].split(",")}
    for cat in MOTIVATION_CATEGORIES:
        feats.append(1.0 if cat in motivations else 0.0)
    return feats


FEATURE_NAMES = (
    NUMERIC_COLS
    + ["gender_m", "dog_owner_yes", "light_level_ordinal"]
    + [f"housing_{c}" for c in ["아파트", "단독주택", "기타"]]
    + [f"occupation_{c}" for c in ["day_present", "commuter", "flexible"]]
    + [f"mortality_{c}" for c in ["low", "mid", "high", "none", "unknown"]]
    + [f"motivation_{c}" for c in MOTIVATION_CATEGORIES]
)


def build_xy(rows: list[dict]) -> tuple:
    X = np.array([build_feature_vector(r) for r in rows])
    y = np.array([[float(r[c]) for c in SCORE_COLS] for r in rows])
    return X, y


def top1_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Does the argmax candidate match between true and predicted score vectors?"""
    true_top1 = y_true.argmax(axis=1)
    pred_top1 = y_pred.argmax(axis=1)
    return float((true_top1 == pred_top1).mean())


def mean_row_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Average Spearman rank correlation between true and predicted score
    vectors, computed per row (per persona) then averaged."""
    corrs = []
    for t, p in zip(y_true, y_pred):
        rho, _ = spearmanr(t, p)
        if not np.isnan(rho):
            corrs.append(rho)
    return float(np.mean(corrs))


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    mae_per_plant = mean_absolute_error(y_true, y_pred, multioutput="raw_values")
    print(f"\n--- {name} ---")
    print(f"overall MAE: {mae_per_plant.mean():.3f}")
    for plant, mae in zip(CANDIDATE_NAMES, mae_per_plant):
        print(f"  {plant}: MAE={mae:.3f}")
    print(f"row-wise Spearman (mean): {mean_row_spearman(y_true, y_pred):.3f}")
    print(f"top-1 accuracy: {top1_accuracy(y_true, y_pred):.3f}")


def main():
    """Train the structured-variable baseline and evaluate on val, with a
    constant (train-mean) baseline for comparison."""
    rows = load_joined_rows()
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    print(f"train rows: {len(train_rows)}, val rows: {len(val_rows)}")

    X_train, y_train = build_xy(train_rows)
    X_val, y_val = build_xy(val_rows)

    # constant baseline: always predict the train-set mean score vector
    mean_vector = y_train.mean(axis=0)
    y_pred_baseline = np.tile(mean_vector, (len(y_val), 1))
    evaluate("Baseline (train-mean, ignores persona)", y_val, y_pred_baseline)

    model = RandomForestRegressor(
        n_estimators=config.RF_N_ESTIMATORS,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    evaluate("RandomForestRegressor (structured features)", y_val, y_pred)

    pred_top1_idx = y_pred.argmax(axis=1)
    n_unique_top1 = len(set(pred_top1_idx.tolist()))
    pred_top5_tuples = [tuple(np.argsort(-row)[:5]) for row in y_pred]
    n_unique_top5 = len(set(pred_top5_tuples))
    print(f"\nprediction diversity on val ({len(y_pred)} rows): "
          f"{n_unique_top1} distinct predicted top-1 classes, "
          f"{n_unique_top5} distinct predicted top-5 orderings")

    importances = model.feature_importances_
    order = np.argsort(importances)[::-1][:10]
    print("\ntop 10 feature importances:")
    for i in order:
        print(f"  {FEATURE_NAMES[i]}: {importances[i]:.3f}")


if __name__ == "__main__":
    main()
