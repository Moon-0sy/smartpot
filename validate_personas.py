"""
Validate sampled persona instances against archetype design targets.

check_tau_predictability(): fits a RandomForestRegressor predicting
regularity_tau from the visible psychology/demographic/behavioral variables
(excluding instance_id/archetype_id/archetype_name/conflict_type, which are
archetype-identifying, and self_report_regularity, which is a separate noisy
proxy of the same tau and would leak target information). A low R^2 here
means tau isn't trivially reconstructable from the persona features alone.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

import config

TARGET_COL = "regularity_tau"
DROP_COLS = [
    "instance_id", "archetype_id", "conflict_type",
    "regularity_tau", "self_report_regularity",
]
CATEGORICAL_COLS = ["housing_type", "gender", "occupation_type", "mortality_rate", "motivation_type"]

N_ESTIMATORS = 200
TEST_SIZE = 0.2


def load_instances(path: str) -> pd.DataFrame:
    """Load sampled persona instances from a CSV or JSON file."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Instances file not found: {data_path}")
    if data_path.suffix.lower() == ".json":
        return pd.read_json(data_path)
    return pd.read_csv(data_path)


def check_tau_predictability(df: pd.DataFrame) -> float:
    """Fit RandomForestRegressor(regularity_tau ~ visible features) on a
    train/test split and return the test-set R^2."""
    y = df[TARGET_COL]
    X = pd.get_dummies(df.drop(columns=DROP_COLS), columns=CATEGORICAL_COLS)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=config.RANDOM_SEED,
    )

    model = RandomForestRegressor(n_estimators=N_ESTIMATORS, random_state=config.RANDOM_SEED)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return r2_score(y_test, y_pred)


def main():
    parser = argparse.ArgumentParser(description="Validate sampled persona instances")
    parser.add_argument("--data", type=str, default="data/outputs/instances/archetype_instances.csv",
                         help="Path to sampled instances CSV/JSON (default: data/outputs/instances/archetype_instances.csv)")
    args = parser.parse_args()

    df = load_instances(args.data)
    r2 = check_tau_predictability(df)
    print(f"RandomForest regularity_tau ~ visible features: R^2 = {r2:.4f} (n={len(df)}, test_size={TEST_SIZE})")


if __name__ == "__main__":
    main()
