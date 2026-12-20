"""Expand the 1000 sampled persona instances into 6000 persona-environment
combinations (dog ownership x home light level) for the persona -> plant
recommendation dataset (사용자 확정, 2026-08-24).

This is pure data recombination — no LLM calls, no cost, fully reversible.
"""
import csv
from pathlib import Path

import config

IN_PATH = Path("data/outputs/instances/archetype_instances_survey_parsed.csv")
OUT_PATH = Path("data/outputs/instances/archetype_instances_env6000.csv")

# Shorthand used in env_id suffixes only (not shown to the LLM).
DOG_CODE = {"있음": "DY", "없음": "DN"}
LIGHT_CODE = {
    "낮은 광도(300~800 Lux)": "Llow",
    "중간 광도(800~1,500 Lux)": "Lmid",
    "높은 광도(1,500~10,000 Lux)": "Lhigh",
}


def load_instances(path: Path) -> list[dict]:
    """Load the 1000-row sampled instance pool."""
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def expand(rows: list[dict]) -> list[dict]:
    """Cross each instance with every (dog_owner, light_level) combination."""
    out_rows = []
    for row in rows:
        for dog_owner in config.DOG_OWNER_VALUES:
            for light_level in config.LIGHT_LEVELS:
                env_id = f"{row['instance_id']}_{DOG_CODE[dog_owner]}_{LIGHT_CODE[light_level]}"
                out_rows.append({
                    "env_id": env_id,
                    **row,
                    "dog_owner": dog_owner,
                    "light_level": light_level,
                })
    return out_rows


def main():
    """Write the 6000-row expanded instance pool."""
    rows = load_instances(IN_PATH)
    expanded = expand(rows)

    assert len(expanded) == len(rows) * config.N_ENV_PER_INSTANCE, (
        f"expected {len(rows) * config.N_ENV_PER_INSTANCE} rows, got {len(expanded)}"
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(expanded[0].keys()))
        writer.writeheader()
        writer.writerows(expanded)

    print(f"{len(rows)} instances x {config.N_ENV_PER_INSTANCE} envs = {len(expanded)} rows -> {OUT_PATH}")


if __name__ == "__main__":
    main()
