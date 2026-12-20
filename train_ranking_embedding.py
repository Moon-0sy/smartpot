"""Persona-text-embedding -> ranking prediction (사용자 확정, 2026-08-26:
"X는 persona_text 임베딩, y는 랭킹 예측 방식으로").

Reuses train_baseline_embedding.py's X (persona_text embeddings) and
score_* targets (as graded relevance, 1-10), but reports the task as a
RANKING problem rather than raw regression: NDCG@5 (standard IR ranking
metric — did the model put the truly-preferred items near the top of its
predicted order?) alongside Spearman rank correlation and top-1 accuracy,
plus example predicted top-5 rankings for a few personas so the output is
legible as an actual ranking, not just error numbers.
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import ndcg_score

import config
from train_baseline_embedding import (
    CANDIDATE_NAMES,
    build_xy,
    load_joined_rows,
    mean_row_spearman,
    top1_accuracy,
)

NDCG_K = 5


def mean_ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = NDCG_K) -> float:
    """sklearn's ndcg_score expects 2D arrays of (n_samples, n_items) — exactly
    our (row, candidate) shape, with y_true as graded relevance (the 1-10
    scores) and y_pred as the predicted ranking scores."""
    return float(ndcg_score(y_true, y_pred, k=k))


def print_example_rankings(rows, y_true, y_pred, n=5):
    """Show predicted vs actual top-5 ranking for a few personas, so the
    ranking output is concrete, not just aggregate metrics."""
    print(f"\n예시 {n}건: 예측 순위 vs 실제 순위(모델이 진술한 rank_1~5)", flush=True)
    for i in range(min(n, len(rows))):
        pred_order = [CANDIDATE_NAMES[j] for j in np.argsort(-y_pred[i])[:5]]
        true_top5 = [rows[i][f"rank_{r}"] for r in range(1, 6)]
        print(f"  {rows[i]['env_id']}", flush=True)
        print(f"    예측: {pred_order}", flush=True)
        print(f"    실제: {true_top5}", flush=True)


def main():
    """Train the embedding-based model and report ranking-specific metrics."""
    rows = load_joined_rows()
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    print(f"train rows: {len(train_rows)}, val rows: {len(val_rows)}", flush=True)

    X_train, y_train = build_xy(train_rows)
    X_val, y_val = build_xy(val_rows)

    mean_vector = y_train.mean(axis=0)
    y_pred_baseline = np.tile(mean_vector, (len(y_val), 1))
    print("\n--- Baseline (train-mean, ignores persona) ---", flush=True)
    print(f"NDCG@{NDCG_K}: {mean_ndcg_at_k(y_val, y_pred_baseline):.3f}", flush=True)
    print(f"Spearman: {mean_row_spearman(y_val, y_pred_baseline):.3f}", flush=True)
    print(f"top-1 accuracy: {top1_accuracy(y_val, y_pred_baseline):.3f}", flush=True)

    print("\nfitting RandomForestRegressor (persona_text embeddings, ranking target)...", flush=True)
    model = RandomForestRegressor(
        n_estimators=config.RF_N_ESTIMATORS,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
        verbose=1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)

    print("\n--- RandomForestRegressor (embeddings -> ranking) ---", flush=True)
    print(f"NDCG@{NDCG_K}: {mean_ndcg_at_k(y_val, y_pred):.3f}", flush=True)
    print(f"Spearman: {mean_row_spearman(y_val, y_pred):.3f}", flush=True)
    print(f"top-1 accuracy: {top1_accuracy(y_val, y_pred):.3f}", flush=True)

    print_example_rankings(val_rows, y_val, y_pred)


if __name__ == "__main__":
    main()
