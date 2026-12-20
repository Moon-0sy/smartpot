"""Split the final persona -> plant preference dataset into train/val/test.

Split at the instance_id level, not row level: each base instance (~1000 of
them) has 6 duplicated environment rows (env_id = "{instance_id}_{dog}_
{light}"), so a row-level random split would let the same person's other
environments leak across train/val/test and inflate validation/test scores.

Ratios are config.TRAIN_RATIO / VAL_RATIO / TEST_RATIO (사용자 확정,
2026-08-25: "학습/검증/테스트로 나눠서 진행" — 교수님 지시).
"""
import csv
import random
from pathlib import Path

import config

IN_PATH = Path("data/outputs/plant_preferences/persona_plant_preferences_final.csv")


def instance_id_of(env_id: str) -> str:
    """'A1_0001_DY_Llow' -> 'A1_0001' (strip the trailing dog/light suffix)."""
    return env_id.rsplit("_", 2)[0]


def assign_splits(instance_ids: list[str], seed: int) -> dict:
    """Shuffle instance_ids deterministically and cut into train/val/test."""
    ids = sorted(set(instance_ids))  # sort first so shuffle result doesn't depend on input order
    random.Random(seed).shuffle(ids)

    n = len(ids)
    n_train = round(n * config.TRAIN_RATIO)
    n_val = round(n * config.VAL_RATIO)

    split_of = {}
    for i, iid in enumerate(ids):
        if i < n_train:
            split_of[iid] = "train"
        elif i < n_train + n_val:
            split_of[iid] = "val"
        else:
            split_of[iid] = "test"
    return split_of


def main():
    """Add a 'split' column to the final dataset in place and print a summary."""
    with open(IN_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        row["_instance_id"] = instance_id_of(row["env_id"])

    split_of = assign_splits([row["_instance_id"] for row in rows], seed=config.RANDOM_SEED)

    for row in rows:
        row["split"] = split_of[row["_instance_id"]]
        del row["_instance_id"]

    fieldnames = [k for k in rows[0].keys()]
    with open(IN_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    counts = {"train": 0, "val": 0, "test": 0}
    instance_counts = {"train": set(), "val": set(), "test": set()}
    for row in rows:
        counts[row["split"]] += 1
    for iid, split in split_of.items():
        instance_counts[split].add(iid)

    print(f"instances: train={len(instance_counts['train'])} "
          f"val={len(instance_counts['val'])} test={len(instance_counts['test'])}")
    print(f"rows:      train={counts['train']} val={counts['val']} test={counts['test']}")
    print(f"Wrote 'split' column -> {IN_PATH}")


if __name__ == "__main__":
    main()
