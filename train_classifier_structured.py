"""Top-1 classification with class weighting, structured-variable input
(사용자 확정, 2026-08-25: "클래스 가중치 걸어서 다시 돌려줘" — regression
target(score_*)으로는 top-1 정확도가 베이스라인을 못 넘어서, top1을 직접
10-클래스 분류 문제로 재구성하고 class_weight='balanced'를 적용해본다).

class_weight is a classification-only concept (regression has no notion of
"class"), so this reframes the task: y = top1 (10 classes) instead of
score_* (10 continuous targets). Reuses the same X encoding as
train_baseline_structured.py.
"""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

import config
from generate_plant_preferences import CANDIDATE_PLANTS
from train_baseline_structured import (
    SCORE_COLS,
    STRUCTURED_PATH,
    FINAL_PATH,
    build_feature_vector,
    FEATURE_NAMES,
)

CANDIDATE_NAMES = [kor for kor, *_ in CANDIDATE_PLANTS]


def load_joined_rows() -> list[dict]:
    with open(STRUCTURED_PATH, encoding="utf-8-sig") as f:
        structured_by_id = {r["env_id"]: r for r in csv.DictReader(f)}
    with open(FINAL_PATH, encoding="utf-8-sig") as f:
        final_rows = list(csv.DictReader(f))

    joined = []
    for row in final_rows:
        s = structured_by_id.get(row["env_id"])
        if s is None:
            continue
        if row["top1"].strip() not in CANDIDATE_NAMES:
            continue  # exclude error/messy top1 rows (not an exact candidate name)
        joined.append({**s, **row})
    return joined


def build_xy(rows: list[dict]) -> tuple:
    X = np.array([build_feature_vector(r) for r in rows])
    y = np.array([CANDIDATE_NAMES.index(r["top1"].strip()) for r in rows])
    return X, y


def main():
    """Train a class-weighted RandomForestClassifier on top1 and compare
    against a majority-class baseline, reporting per-class metrics so we can
    see whether minority plants (e.g. 군자란, 박쥐란) get predicted at all."""
    rows = load_joined_rows()
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    print(f"train rows: {len(train_rows)}, val rows: {len(val_rows)}", flush=True)

    X_train, y_train = build_xy(train_rows)
    X_val, y_val = build_xy(val_rows)

    train_counts = Counter(y_train)
    print("train class distribution:", flush=True)
    for i, name in enumerate(CANDIDATE_NAMES):
        print(f"  {name}: {train_counts.get(i, 0)}", flush=True)

    # majority-class baseline
    majority_class = train_counts.most_common(1)[0][0]
    y_pred_majority = np.full_like(y_val, majority_class)
    print(f"\n--- Baseline (always predict '{CANDIDATE_NAMES[majority_class]}') ---", flush=True)
    print(f"accuracy: {accuracy_score(y_val, y_pred_majority):.3f}", flush=True)
    print(classification_report(
        y_val, y_pred_majority, labels=range(len(CANDIDATE_NAMES)),
        target_names=CANDIDATE_NAMES, zero_division=0,
    ), flush=True)

    print("fitting class-weighted RandomForestClassifier...", flush=True)
    model = RandomForestClassifier(
        n_estimators=config.RF_N_ESTIMATORS,
        class_weight="balanced",
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
        verbose=1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)

    print("\n--- RandomForestClassifier (class_weight='balanced') ---", flush=True)
    print(f"accuracy: {accuracy_score(y_val, y_pred):.3f}", flush=True)
    print(classification_report(
        y_val, y_pred, labels=range(len(CANDIDATE_NAMES)),
        target_names=CANDIDATE_NAMES, zero_division=0,
    ), flush=True)

    importances = model.feature_importances_
    order = np.argsort(importances)[::-1][:10]
    print("top 10 feature importances:", flush=True)
    for i in order:
        print(f"  {FEATURE_NAMES[i]}: {importances[i]:.3f}", flush=True)


if __name__ == "__main__":
    main()
