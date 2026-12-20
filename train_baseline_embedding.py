"""Persona -> plant preference model using persona_text embeddings as input,
for direct comparison against train_baseline_structured.py (사용자 확정,
2026-08-25: "둘 다 해볼게"). Same model class, hyperparameters, split, and
metrics as the structured-variable version so the comparison isolates the
effect of the X representation, not confounded by a different model choice.

X: text-embedding-3-small vectors (1536-dim) from generate_persona_embeddings.py
y: score_* (10 candidates' 1-10 preference scores), same as the structured version
"""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

import config
from generate_plant_preferences import CANDIDATE_PLANTS

EMBEDDINGS_PATH = Path("data/outputs/plant_preferences/persona_embeddings.csv")
FINAL_PATH = Path("data/outputs/plant_preferences/persona_plant_preferences_final.csv")

CANDIDATE_NAMES = [kor for kor, *_ in CANDIDATE_PLANTS]
SCORE_COLS = [f"score_{name}" for name in CANDIDATE_NAMES]


def load_joined_rows() -> list[dict]:
    """Join embeddings with targets+split (final dataset) on env_id, dropping
    partial rows (some scores missing), same filter as the structured version."""
    with open(EMBEDDINGS_PATH, encoding="utf-8-sig") as f:
        emb_rows = list(csv.DictReader(f))
    emb_cols = [c for c in emb_rows[0].keys() if c.startswith("emb_")]
    emb_by_id = {r["env_id"]: r for r in emb_rows}

    with open(FINAL_PATH, encoding="utf-8-sig") as f:
        final_rows = list(csv.DictReader(f))

    joined = []
    for row in final_rows:
        e = emb_by_id.get(row["env_id"])
        if e is None:
            continue
        if any(not row[c].strip() for c in SCORE_COLS):
            continue
        joined.append({**e, **row, "_emb_cols": emb_cols})
    return joined


def build_xy(rows: list[dict]) -> tuple:
    emb_cols = rows[0]["_emb_cols"]
    X = np.array([[float(r[c]) for c in emb_cols] for r in rows])
    y = np.array([[float(r[c]) for c in SCORE_COLS] for r in rows])
    return X, y


def top1_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true.argmax(axis=1) == y_pred.argmax(axis=1)).mean())


def mean_row_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    corrs = []
    for t, p in zip(y_true, y_pred):
        rho, _ = spearmanr(t, p)
        if not np.isnan(rho):
            corrs.append(rho)
    return float(np.mean(corrs))


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    mae_per_plant = mean_absolute_error(y_true, y_pred, multioutput="raw_values")
    print(f"\n--- {name} ---", flush=True)
    print(f"overall MAE: {mae_per_plant.mean():.3f}", flush=True)
    for plant, mae in zip(CANDIDATE_NAMES, mae_per_plant):
        print(f"  {plant}: MAE={mae:.3f}", flush=True)
    print(f"row-wise Spearman (mean): {mean_row_spearman(y_true, y_pred):.3f}", flush=True)
    print(f"top-1 accuracy: {top1_accuracy(y_true, y_pred):.3f}", flush=True)


def main():
    """Train the embedding-based model and evaluate on val, same protocol as
    train_baseline_structured.py."""
    rows = load_joined_rows()
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    print(f"train rows: {len(train_rows)}, val rows: {len(val_rows)}", flush=True)

    X_train, y_train = build_xy(train_rows)
    X_val, y_val = build_xy(val_rows)
    print(f"feature dim: {X_train.shape[1]}", flush=True)

    mean_vector = y_train.mean(axis=0)
    y_pred_baseline = np.tile(mean_vector, (len(y_val), 1))
    evaluate("Baseline (train-mean, ignores persona)", y_val, y_pred_baseline)

    print("fitting RandomForestRegressor...", flush=True)
    model = RandomForestRegressor(
        n_estimators=config.RF_N_ESTIMATORS,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
        verbose=2,  # per-tree progress from joblib, so long fits aren't silent
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    evaluate("RandomForestRegressor (persona_text embeddings)", y_val, y_pred)


if __name__ == "__main__":
    main()
