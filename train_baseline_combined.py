"""Persona -> plant preference model with COMBINED input: structured
variables concatenated with persona_text embeddings (사용자 확정,
2026-08-26: "구조화랑 임베딩을 결합해봐"). Still model-selection/comparison
on val — test set untouched.

X: structured feature vector (train_baseline_structured.py) ++ 1536-dim
   embedding vector (train_baseline_embedding.py), concatenated per row.
y: score_* (10 candidates' 1-10 preference scores), same as both prior runs.
"""
import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

import config
from train_baseline_structured import (
    STRUCTURED_PATH,
    build_feature_vector,
    FEATURE_NAMES as STRUCTURED_FEATURE_NAMES,
)
from train_baseline_embedding import (
    EMBEDDINGS_PATH,
    CANDIDATE_NAMES,
    SCORE_COLS,
    mean_row_spearman,
    top1_accuracy,
    evaluate,
)

FINAL_PATH = Path("data/outputs/plant_preferences/persona_plant_preferences_final.csv")


def load_joined_rows() -> list[dict]:
    """Join structured features + embeddings + targets/split on env_id,
    dropping rows missing any of the three or with partial scores."""
    with open(STRUCTURED_PATH, encoding="utf-8-sig") as f:
        structured_by_id = {r["env_id"]: r for r in csv.DictReader(f)}
    with open(EMBEDDINGS_PATH, encoding="utf-8-sig") as f:
        emb_rows = list(csv.DictReader(f))
    emb_cols = [c for c in emb_rows[0].keys() if c.startswith("emb_")]
    emb_by_id = {r["env_id"]: r for r in emb_rows}
    with open(FINAL_PATH, encoding="utf-8-sig") as f:
        final_rows = list(csv.DictReader(f))

    joined = []
    for row in final_rows:
        s = structured_by_id.get(row["env_id"])
        e = emb_by_id.get(row["env_id"])
        if s is None or e is None:
            continue
        if any(not row[c].strip() for c in SCORE_COLS):
            continue
        joined.append({**s, **e, **row, "_emb_cols": emb_cols})
    return joined


def build_xy(rows: list[dict]) -> tuple:
    emb_cols = rows[0]["_emb_cols"]
    X = np.array([
        build_feature_vector(r) + [float(r[c]) for c in emb_cols]
        for r in rows
    ])
    y = np.array([[float(r[c]) for c in SCORE_COLS] for r in rows])
    return X, y


def main():
    """Train the combined-feature model and evaluate on val, same protocol
    as the structured-only and embedding-only runs."""
    rows = load_joined_rows()
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    print(f"train rows: {len(train_rows)}, val rows: {len(val_rows)}", flush=True)

    X_train, y_train = build_xy(train_rows)
    X_val, y_val = build_xy(val_rows)
    print(f"feature dim: {X_train.shape[1]} "
          f"({len(STRUCTURED_FEATURE_NAMES)} structured + "
          f"{X_train.shape[1] - len(STRUCTURED_FEATURE_NAMES)} embedding)", flush=True)

    mean_vector = y_train.mean(axis=0)
    y_pred_baseline = np.tile(mean_vector, (len(y_val), 1))
    evaluate("Baseline (train-mean, ignores persona)", y_val, y_pred_baseline)

    print("\nfitting RandomForestRegressor (structured + embedding)...", flush=True)
    model = RandomForestRegressor(
        n_estimators=config.RF_N_ESTIMATORS,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
        verbose=1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    evaluate("RandomForestRegressor (structured + embedding, combined)", y_val, y_pred)

    # Diversity check: does the model actually vary its predicted ranking
    # across personas, or just repeat a near-constant order regardless of
    # input (as observed for the embedding-only ranking run)?
    pred_top1_idx = y_pred.argmax(axis=1)
    n_unique_top1 = len(set(pred_top1_idx.tolist()))
    pred_top5_tuples = [tuple(np.argsort(-row)[:5]) for row in y_pred]
    n_unique_top5 = len(set(pred_top5_tuples))
    print(f"\nprediction diversity on val ({len(y_pred)} rows): "
          f"{n_unique_top1} distinct predicted top-1 classes, "
          f"{n_unique_top5} distinct predicted top-5 orderings", flush=True)

    print("\n예시 5건: 예측 순위 vs 실제 순위", flush=True)
    for i in range(5):
        pred_order = [CANDIDATE_NAMES[j] for j in np.argsort(-y_pred[i])[:5]]
        true_top5 = [val_rows[i][f"rank_{r}"] for r in range(1, 6)]
        print(f"  {val_rows[i]['env_id']} (광도: {val_rows[i]['light_level']})", flush=True)
        print(f"    예측: {pred_order}", flush=True)
        print(f"    실제: {true_top5}", flush=True)

    importances = model.feature_importances_
    top_structured = sorted(
        ((STRUCTURED_FEATURE_NAMES[i], importances[i]) for i in range(len(STRUCTURED_FEATURE_NAMES))),
        key=lambda x: -x[1],
    )[:5]
    structured_total = importances[:len(STRUCTURED_FEATURE_NAMES)].sum()
    embedding_total = importances[len(STRUCTURED_FEATURE_NAMES):].sum()
    print(f"\nfeature-importance mass: structured={structured_total:.3f}, embedding={embedding_total:.3f}", flush=True)
    print("top 5 structured features:", flush=True)
    for name, imp in top_structured:
        print(f"  {name}: {imp:.3f}", flush=True)


if __name__ == "__main__":
    main()
