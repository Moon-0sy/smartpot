"""
Sample 1000 synthetic persona instances from the 8 archetypes in
archetypes_v3.xlsx.

Each archetype's point values (mu) are treated as the mean of a normal
distribution; sigma is assigned per variable-type rule from config.py and
clipped to the variable's valid range. Instance counts are split evenly
across the 8 archetypes (remainder distributed to the first archetypes).

housing_type is NOT sampled from the archetype's fixed value / a uniform
categorical pool. It is drawn from an age-conditioned distribution grounded
in 국토교통부 「2024년도 주거실태조사」(2025.11.16 발표). See
AGE_HOUSING_DISTRIBUTION below for which cells are direct survey figures
and which are researcher assumptions (proportional allocation of an
unreported residual share). With config.AGE_CLIP = (20, 59) (사용자 확정,
2026-08-07, 20대-50대만 포함), the 고령 (65+) band below is never exercised
by the current run — it is kept for documentation completeness / in case
AGE_CLIP changes.

self_report_regularity conflict cases ("self-report vs sensor") are decided
per-instance at config.CONFLICT_PROBABILITY=0.20, uniformly across all 8
archetypes (사용자 확정, 2026-08-07). Previously this was archetype-level
(only A2 = 20대 여성 commuter, 100% conflict), which confounded the conflict
pattern with that one archetype's demographic identity. See config.py for
the probability's source/rationale.

KNOWN LIMITATION (사용자 확인, 2026-08-06, 문서화만 하고 코드는 변경하지 않기로
결정): VARYING_CATEGORICAL_VARS (occupation_type/mortality_rate/motivation_type)
are each resampled independently of regularity_tau. Since tau stays anchored
to the archetype's own regularity_tau_mu regardless of which categorical
values an instance ends up with, an instance can land on a combination the
archetype design never intended — e.g. occupation_type resampled away from
A1's "day_present" to "commuter" while regularity_tau stays near A1's 0.9.
This is accepted as-is; do not "fix" by correlating categorical resampling
with tau without an explicit user decision on the rule (Rule 1).

BIG FIVE VALUE GROUNDING (사용자 확정, 2026-08-XX). The archetype-level mu
values for conscientiousness/openness/agreeableness/neuroticism_R all follow
the same monotonic 1->5 gradient used elsewhere in the archetype table
(A3 lowest -> A1/A5/A6 highest). That single gradient has two different
justifications depending on the trait, and they should not be conflated:

  - conscientiousness, agreeableness, neuroticism_R (stability): grounded in
    the personality "maturity principle" (Roberts, Walton & Viechtbauer,
    2006, Psychological Bulletin — meta-analysis of mean-level personality
    change across the lifespan): conscientiousness and agreeableness rise
    with age into midlife, neuroticism falls (i.e. neuroticism_R, its
    reverse-scored stability version, rises). The archetype gradient tracks
    AGE for these three, consistent with that literature.

  - openness: general personality literature does NOT show a simple
    monotonic age->openness increase (openness typically rises into early
    adulthood then plateaus/declines — no clean lifespan trend past that).
    Reusing the age gradient for openness is therefore reframed as a
    DIFFERENT, domain-specific construct — "openness to horticultural
    experimentation" — which tracks plant_knowledge / hands-on gardening
    exposure rather than chronological age. Numerically the value is the
    same as the age-based gradient only because, in this archetype set,
    plant_knowledge and age happen to move together; the two constructs
    are not claimed to be interchangeable in general.
"""

import argparse
import csv
import hashlib
import json
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from openpyxl import load_workbook

import config

# conscientiousness/agreeableness track the age-based "maturity principle"
# gradient; openness reuses the same numbers but represents a different,
# domain-specific construct (openness to horticultural experimentation,
# tracking plant_knowledge rather than age) — see module docstring
# "BIG FIVE VALUE GROUNDING" for why these aren't interchangeable.
ORDINAL_1_5_VARS = [
    "garden_level", "management_hours", "plant_knowledge",
    "conscientiousness", "openness", "agreeableness",
    "nature_relatedness", "self_efficacy", "plant_attitudes",
]
ORDINAL_1_4_VARS = ["income_education"]

# gender is the only categorical variable that never varies across instances
FIXED_VARS = ["gender"]
GENDER_CODE = {"여성": "f", "남성": "m"}  # 사용자 확정, 2026-08-07: gender column uses f/m

# These vary per instance: with CATEGORICAL_STAY_PROB, keep the archetype's
# value; otherwise draw uniformly from all distinct values seen in the data.
# NOTE: housing_type is handled separately (age-conditioned) — see
# sample_housing_type() and AGE_HOUSING_DISTRIBUTION below.
VARYING_CATEGORICAL_VARS = [
    "occupation_type", "mortality_rate", "motivation_type",
]

# ---------------------------------------------------------------------------
# housing_type: age-conditioned distribution
#
# Source: 국토교통부, 「2024년도 주거실태조사」, 2025.11.16 발표
# (조사기관: 국토연구원·한국리서치, 표본 61,000가구)
#
# Only four housing-structure figures are directly reported in the survey
# excerpt available to this project:
#   - 청년가구(19~34세): 기타(고시원 등 주택 이외 거처) 17.9%           [직접 보고]
#   - 신혼부부가구: 아파트 73.4%                                        [직접 보고, 사용 안 함 — 혼인상태 변수 없음]
#   - 전체 평균: 아파트 53.1%                                           [직접 보고]
#   - 고령가구: 단독주택 39.2%                                          [직접 보고]
#
# The remaining cells in each age band are NOT reported by the survey.
# Per project convention (no fabricated conversion rules), the residual
# share in each band is allocated proportionally using the overall
# population 아파트:단독주택 ratio (53.1 : 46.9) as the only available
# anchor. Every ASSUMPTION-tagged value below is a researcher assumption,
# not a survey figure, and should be reported as such in the methods
# section / limitations.
#
# 신혼부부가구(73.4% 아파트) is a marital-status category, not an age band,
# and is intentionally NOT mapped onto any age range — doing so would
# conflate household type with age. (Decision: 2026-08, not revisited.)
# ---------------------------------------------------------------------------
AGE_HOUSING_DISTRIBUTION = {
    "청년": {  # 19-34세
        "min_age": 19, "max_age": 34,
        "아파트": 0.436,     # ASSUMPTION: 잔여 82.1%를 전체평균 비율(53.1:46.9)로 비례배분
        "단독주택": 0.385,   # ASSUMPTION: 위와 동일
        "기타": 0.179,       # 직접 보고: 고시원 등 주택 이외 거처
    },
    "일반": {  # 35-64세, 전체 평균 근사
        "min_age": 35, "max_age": 64,
        "아파트": 0.531,     # 직접 보고
        "단독주택": 0.439,   # ASSUMPTION: 잔여 46.9% 대부분을 단독주택에 배정
        "기타": 0.030,       # ASSUMPTION: 세부 근거 없음, 최소 잔여치로 처리
    },
    "고령": {  # 65세 이상 — 현재 AGE_CLIP=(20,60)에서는 도달 불가
        "min_age": 65, "max_age": 200,
        "아파트": 0.323,     # ASSUMPTION: 잔여 60.8%를 전체평균 비율로 비례배분
        "단독주택": 0.392,   # 직접 보고
        "기타": 0.285,       # ASSUMPTION: 위와 동일
    },
}


def sample_housing_type(age: float) -> str:
    """Draw housing_type from the age-conditioned distribution above.
    See module docstring / AGE_HOUSING_DISTRIBUTION comments for which
    cells are survey figures vs researcher assumptions."""
    for band in AGE_HOUSING_DISTRIBUTION.values():
        if band["min_age"] <= age <= band["max_age"]:
            r = random.random()
            if r < band["아파트"]:
                return "아파트"
            elif r < band["아파트"] + band["단독주택"]:
                return "단독주택"
            else:
                return "기타"
    # Fallback for out-of-range ages (should not occur given AGE_CLIP in config)
    return "아파트"


def load_archetypes(path: str = "data/archetypes_v3.xlsx") -> List[Dict[str, Any]]:
    """Load archetype rows from the archetypes Excel file as a list of dicts."""
    archetype_file = Path(path)
    if not archetype_file.exists():
        raise FileNotFoundError(f"Archetype file not found: {archetype_file}")

    wb = load_workbook(str(archetype_file), data_only=True)
    ws = wb.active

    headers = [ws.cell(1, col).value for col in range(1, ws.max_column + 1)]
    rows = []
    for row_idx in range(2, ws.max_row + 1):
        row = {headers[col - 1]: ws.cell(row_idx, col).value for col in range(1, ws.max_column + 1)}
        if row.get("archetype_id"):
            rows.append(row)
    return rows


def allocate_instance_counts(archetype_ids: List[str], total: int) -> Dict[str, int]:
    """Split total instances evenly across archetypes, remainder to the first ones."""
    base = total // len(archetype_ids)
    remainder = total - base * len(archetype_ids)
    counts = {}
    for i, aid in enumerate(archetype_ids):
        counts[aid] = base + (1 if i < remainder else 0)
    return counts


def sample_clipped_normal(mu: float, sigma: float, clip: tuple, round_to_int: bool = False) -> float:
    """Draw one normal(mu, sigma) sample and clip it to the given (low, high) range."""
    value = random.gauss(mu, sigma)
    value = max(clip[0], min(clip[1], value))
    return round(value) if round_to_int else value


def sample_categorical(archetype_value: Any, value_pool: List[Any]) -> Any:
    """With config.CATEGORICAL_STAY_PROB, keep archetype_value; otherwise pick
    uniformly from value_pool (all distinct values seen across archetypes)."""
    if random.random() < config.CATEGORICAL_STAY_PROB:
        return archetype_value
    return random.choice(value_pool)


def collect_value_pools(archetypes: List[Dict[str, Any]]) -> Dict[str, List[Any]]:
    """Build {variable: [distinct values across all archetypes]} for the
    categorical variables that are allowed to vary per instance."""
    pools = {var: [] for var in VARYING_CATEGORICAL_VARS}
    for var in VARYING_CATEGORICAL_VARS:
        seen = []
        for a in archetypes:
            if a[var] not in seen:
                seen.append(a[var])
        pools[var] = seen
    return pools


def sample_instance(
    archetype: Dict[str, Any],
    instance_index: int,
    value_pools: Dict[str, List[Any]],
) -> Dict[str, Any]:
    """Sample one synthetic persona instance from a single archetype's parameters."""
    instance = {
        "instance_id": f"{archetype['archetype_id']}_{instance_index:04d}",
        "archetype_id": archetype["archetype_id"],
        "conflict_type": None,  # set below once is_conflict is decided
    }

    for var in ORDINAL_1_5_VARS:
        instance[var] = sample_clipped_normal(
            float(archetype[var]), config.ORDINAL_1_5_SIGMA,
            config.ORDINAL_1_5_CLIP, round_to_int=True,
        )

    instance["neuroticism_R"] = sample_clipped_normal(
        float(archetype["neuroticism_R"]), config.NEUROTICISM_SIGMA,
        config.ORDINAL_1_5_CLIP, round_to_int=True,
    )

    for var in ORDINAL_1_4_VARS:
        instance[var] = sample_clipped_normal(
            float(archetype[var]), config.ORDINAL_1_4_SIGMA,
            config.ORDINAL_1_4_CLIP, round_to_int=True,
        )

    instance["age"] = sample_clipped_normal(
        float(archetype["age"]), config.AGE_SIGMA, config.AGE_CLIP, round_to_int=True,
    )

    # housing_type is age-conditioned (see AGE_HOUSING_DISTRIBUTION), not
    # drawn from the archetype's fixed value or a uniform categorical pool.
    instance["housing_type"] = sample_housing_type(instance["age"])

    tau = sample_clipped_normal(
        float(archetype["regularity_tau_mu"]), config.TAU_SIGMA, config.TAU_CLIP,
    )
    instance["regularity_tau"] = round(tau, 4)

    # self_report_regularity is a noisy measurement of tau. Whether THIS
    # instance is a "self-report vs sensor" conflict case is decided
    # per-instance at config.CONFLICT_PROBABILITY, uniformly across all
    # archetypes (see config.py for rationale/source) — not tied to any
    # one archetype's demographic identity.
    is_conflict = random.random() < config.CONFLICT_PROBABILITY
    if is_conflict:
        instance["conflict_type"] = config.CONFLICT_LABEL
        bias = config.CONFLICT_BIAS[config.CONFLICT_LABEL]
        sr = random.gauss(tau + bias, config.CONFLICT_SELF_REPORT_SIGMA)
    else:
        sr = random.gauss(tau, config.SELF_REPORT_SIGMA)
    instance["self_report_regularity"] = round(max(0.0, min(1.0, sr)), 1)

    for var in FIXED_VARS:
        value = archetype[var]
        if var == "gender":
            value = GENDER_CODE.get(value, value)
        instance[var] = value

    for var in VARYING_CATEGORICAL_VARS:
        instance[var] = sample_categorical(archetype[var], value_pools[var])

    return instance


def build_instances(archetypes: List[Dict[str, Any]], total: int) -> List[Dict[str, Any]]:
    """Build `total` sampled persona instances distributed across all archetypes."""
    archetype_ids = [a["archetype_id"] for a in archetypes]
    counts = allocate_instance_counts(archetype_ids, total)
    value_pools = collect_value_pools(archetypes)

    instances = []
    for archetype in archetypes:
        n = counts[archetype["archetype_id"]]
        for i in range(1, n + 1):
            instances.append(sample_instance(archetype, i, value_pools))
    return instances


def write_instances(instances: List[Dict[str, Any]], out_path: Path) -> None:
    """Write instances as JSON or CSV, chosen by out_path's file extension."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.suffix.lower() == ".csv":
        with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(instances[0].keys()))
            writer.writeheader()
            writer.writerows(instances)
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(instances, f, ensure_ascii=False, indent=2)


def sha256_file(path: Path) -> str:
    """Return the hex sha256 digest of a file's contents, or 'MISSING' if it
    doesn't exist. Used so that a downstream reader can verify the exact
    archetypes file / config.py that produced a given output."""
    if not path.exists():
        return "MISSING"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_sha() -> str:
    """Return the current git commit SHA, or 'NOT_A_GIT_REPO' / 'DIRTY:<sha>'
    if uncommitted changes (staged or unstaged) are present. Never raises —
    freeze metadata should not block a run just because git is unavailable."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL
        ).decode()
        dirty = bool(status.strip())
        return f"DIRTY:{sha}" if dirty else sha
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "NOT_A_GIT_REPO"


def collect_config_snapshot() -> Dict[str, Any]:
    """Capture every UPPER_CASE constant in config.py so the metadata file
    records the exact parameters used, independent of config.py's hash
    (which only tells you the file changed, not what changed)."""
    return {
        name: getattr(config, name)
        for name in dir(config)
        if name.isupper() and not name.startswith("_")
    }


def build_run_metadata(
    archetypes_path: Path,
    config_path: Path,
    out_path: Path,
    n_requested: int,
    n_generated: int,
) -> Dict[str, Any]:
    """Assemble the sidecar metadata recorded alongside every generated
    instances file. This is what makes a frozen CSV auditable later:
    without it, there is no way to confirm which seed/config/archetypes
    version produced a given output."""
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": get_git_sha(),
        "random_seed": config.RANDOM_SEED,
        "n_instances_requested": n_requested,
        "n_instances_generated": n_generated,
        "archetypes_file": {
            "path": str(archetypes_path),
            "sha256": sha256_file(archetypes_path),
        },
        "config_file": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
        },
        "config_values": collect_config_snapshot(),
        "output_file": {
            "path": str(out_path),
            "sha256": sha256_file(out_path),
        },
    }


def write_metadata(metadata: Dict[str, Any], out_path: Path) -> Path:
    """Write the sidecar metadata JSON next to out_path, e.g.
    archetype_instances.csv -> archetype_instances_metadata.json."""
    meta_path = out_path.with_name(out_path.stem + "_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return meta_path


def select_repeat_instances(
    instances: List[Dict[str, Any]], n_per_archetype: int
) -> List[Dict[str, Any]]:
    """Randomly select n_per_archetype instances per archetype (사용자 확정,
    2026-08-07: config.N_REPEATS per archetype, random selection) for the
    condition x LLM generation run. Consumes the module-level random state,
    so call after random.seed(config.RANDOM_SEED) for reproducibility."""
    by_archetype: Dict[str, List[Dict[str, Any]]] = {}
    for inst in instances:
        by_archetype.setdefault(inst["archetype_id"], []).append(inst)

    selected = []
    for group in by_archetype.values():
        selected.extend(random.sample(group, n_per_archetype))
    return selected


def check_separation(archetypes: List[Dict[str, Any]]) -> List[str]:
    """Warn (but don't fail) when regularity_tau means for two archetypes sit
    closer than 2*TAU_SIGMA, since that pair's instances will overlap heavily."""
    warnings = []
    threshold = 2 * config.TAU_SIGMA
    for i in range(len(archetypes)):
        for j in range(i + 1, len(archetypes)):
            a, b = archetypes[i], archetypes[j]
            gap = abs(float(a["regularity_tau_mu"]) - float(b["regularity_tau_mu"]))
            if gap < threshold:
                warnings.append(
                    f"{a['archetype_id']}({a['regularity_tau_mu']}) vs "
                    f"{b['archetype_id']}({b['regularity_tau_mu']}) - gap {gap:.3f} < {threshold:.3f}"
                )
    return warnings


def main():
    parser = argparse.ArgumentParser(description="Sample synthetic persona instances from archetypes_v3.xlsx")
    parser.add_argument("--n", type=int, default=config.N_INSTANCES_TOTAL,
                         help=f"Total instances to generate (default: {config.N_INSTANCES_TOTAL})")
    parser.add_argument("--out", type=str, default="data/outputs/instances/archetype_instances.csv",
                         help="Output path (default: data/outputs/instances/archetype_instances.csv)")
    parser.add_argument("--archetypes", type=str, default="data/archetypes_v3.xlsx",
                         help="Path to archetypes Excel file (default: data/archetypes_v3.xlsx)")
    args = parser.parse_args()

    random.seed(config.RANDOM_SEED)

    archetypes_path = Path(args.archetypes)
    archetypes = load_archetypes(str(archetypes_path))
    if len(archetypes) != config.N_ARCHETYPES:
        raise ValueError(
            f"Expected {config.N_ARCHETYPES} archetypes, found {len(archetypes)} in {archetypes_path}"
        )

    instances = build_instances(archetypes, args.n)

    out_path = Path(args.out)
    write_instances(instances, out_path)

    config_path = Path(config.__file__)
    metadata = build_run_metadata(
        archetypes_path=archetypes_path,
        config_path=config_path,
        out_path=out_path,
        n_requested=args.n,
        n_generated=len(instances),
    )
    meta_path = write_metadata(metadata, out_path)

    counts = allocate_instance_counts([a["archetype_id"] for a in archetypes], args.n)
    print(f"Generated {len(instances)} instances -> {out_path}")
    print(f"Run metadata -> {meta_path}")
    for aid, n in counts.items():
        print(f"  {aid}: n={n}")

    selected = select_repeat_instances(instances, config.N_REPEATS)
    selected_path = out_path.with_name(out_path.stem + "_selected" + out_path.suffix)
    write_instances(selected, selected_path)
    print(
        f"\nSelected {len(selected)} instances "
        f"({config.N_REPEATS} per archetype x {config.N_ARCHETYPES} archetypes) "
        f"for condition x LLM generation -> {selected_path}"
    )

    warnings = check_separation(archetypes)
    if warnings:
        print("\n[WARNING] regularity_tau separation rule violations (informational):")
        for w in warnings:
            print(f"  {w}")
    else:
        print("\nAll archetype pairs satisfy the tau separation rule (2*sigma).")


if __name__ == "__main__":
    main()
