"""FINAL, ONE-TIME test-set evaluation of the model selected in
CLAUDE.md("최종 예측 모델: 구조화 변수 + persona_text 임베딩 결합",
2026-08-26) — the combined-input RandomForestRegressor, chosen over
structured-only and embedding-only after model selection on val.

This is the only script in the project that touches the 'test' split. It is
meant to be run once, after model choice is finalized; its output is the
number to report in the paper, not something to iterate against.

X: structured feature vector ++ 1536-dim persona_text embedding, concatenated.
y: score_* (10 candidates' 1-10 preference scores).
"""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon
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


def per_row_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Spearman rho computed per row (per persona), not averaged — needed as
    input to a paired significance test against the baseline's per-row rhos."""
    rhos = []
    for t, p in zip(y_true, y_pred):
        rho, _ = spearmanr(t, p)
        rhos.append(rho if not np.isnan(rho) else 0.0)
    return np.array(rhos)


def significance_test(model_rhos: np.ndarray, baseline_rhos: np.ndarray, n_boot: int = 10000) -> None:
    """Paired test: is the model's per-row Spearman significantly higher
    than the baseline's, row-for-row on the same test set? Two checks:
    (1) Wilcoxon signed-rank test (non-parametric, paired) on the
        model-vs-baseline differences.
    (2) Bootstrap 95% CI on the mean difference (10,000 resamples of rows).
    사용자 확정, 2026-08-26: "유의성 검정 돌려줘" — 지금까지 "베이스라인보다
    유의하게 높다"고 서술한 주장에 실제 통계적 근거를 붙이기 위함."""
    diff = model_rhos - baseline_rhos
    print(f"\n=== 유의성 검정 (n={len(diff)}) ===", flush=True)
    print(f"mean diff (model - baseline): {diff.mean():.4f}", flush=True)

    nonzero = diff[diff != 0]
    if len(nonzero) == 0:
        print("모든 행에서 model == baseline — 검정 불가", flush=True)
        return
    stat, p_value = wilcoxon(nonzero)
    print(f"Wilcoxon signed-rank test: statistic={stat:.1f}, p-value={p_value:.6f}", flush=True)

    rng = np.random.default_rng(config.RANDOM_SEED)
    n = len(diff)
    boot_means = np.array([
        diff[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)
    ])
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    print(f"부트스트랩 95% CI (평균 차이): [{ci_low:.4f}, {ci_high:.4f}] ({n_boot}회 리샘플)", flush=True)
    print(f"결론: 0이 CI 밖에 있음 = 유의함 → {'유의함 (0이 CI 밖)' if ci_low > 0 or ci_high < 0 else '유의하지 않음 (0이 CI 안에 포함)'}", flush=True)


def build_xy(rows: list[dict]) -> tuple:
    emb_cols = rows[0]["_emb_cols"]
    X = np.array([
        build_feature_vector(r) + [float(r[c]) for c in emb_cols]
        for r in rows
    ])
    y = np.array([[float(r[c]) for c in SCORE_COLS] for r in rows])
    return X, y


def main():
    """Fit the final model on train (unchanged from model-selection runs)
    and evaluate ONCE on the held-out test split."""
    rows = load_joined_rows()
    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"train rows: {len(train_rows)}, TEST rows: {len(test_rows)}", flush=True)
    print("*** this is the final, one-time test evaluation ***", flush=True)

    X_train, y_train = build_xy(train_rows)
    X_test, y_test = build_xy(test_rows)
    print(f"feature dim: {X_train.shape[1]} "
          f"({len(STRUCTURED_FEATURE_NAMES)} structured + "
          f"{X_train.shape[1] - len(STRUCTURED_FEATURE_NAMES)} embedding)", flush=True)

    mean_vector = y_train.mean(axis=0)
    y_pred_baseline = np.tile(mean_vector, (len(y_test), 1))
    evaluate("Baseline (train-mean, ignores persona) — TEST", y_test, y_pred_baseline)

    print("\nfitting final RandomForestRegressor (structured + embedding)...", flush=True)
    model = RandomForestRegressor(
        n_estimators=config.RF_N_ESTIMATORS,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
        verbose=1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    evaluate("FINAL MODEL (structured + embedding, combined) — TEST", y_test, y_pred)

    model_rhos = per_row_spearman(y_test, y_pred)
    baseline_rhos = per_row_spearman(y_test, y_pred_baseline)
    significance_test(model_rhos, baseline_rhos)

    pred_top1_idx = y_pred.argmax(axis=1)
    n_unique_top1 = len(set(pred_top1_idx.tolist()))
    pred_top5_tuples = [tuple(np.argsort(-row)[:5]) for row in y_pred]
    n_unique_top5 = len(set(pred_top5_tuples))
    print(f"\nprediction diversity on TEST ({len(y_pred)} rows): "
          f"{n_unique_top1} distinct predicted top-1 classes, "
          f"{n_unique_top5} distinct predicted top-5 orderings", flush=True)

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
