N_ARCHETYPES = 8
N_CONDITIONS = 3
N_REPEATS = 10

# LLM model, fixed per project rule (CLAUDE.md 절대 규칙 6) — do not change
# without explicit user approval, even "for better results".
# 2026-08-17: Anthropic -> OpenAI로 전환 (사용자 확정, Anthropic 키 미보유).
MODEL_NAME = "gpt-4o-mini"

# Instance generation (build_archetype_config.py)
N_INSTANCES_TOTAL = 1000
RANDOM_SEED = 20260805

# Distribution sigma rules by variable type
# Ordinal 1-5 items: min archetype gap is 1 -> 2*sigma <= 1.0 separation rule
ORDINAL_1_5_SIGMA = 0.4
ORDINAL_1_5_CLIP = (1, 5)

# neuroticism_R uses a wider sigma to avoid circular correlation with regularity_tau
NEUROTICISM_SIGMA = 0.6

# Ordinal 1-4 item (income_education)
ORDINAL_1_4_SIGMA = 0.4
ORDINAL_1_4_CLIP = (1, 4)

# Continuous variables
AGE_SIGMA = 4.0
AGE_CLIP = (20, 59)  # study population: 20s-50s only, 60 excluded (사용자 확정, 2026-08-07)

# Latent regularity variable (core dependent variable for sensor-based inference test)
TAU_SIGMA = 0.10
TAU_CLIP = (0.0, 1.0)

# self_report_regularity is a noisy *measurement* of tau, not a deterministic
# transform of it. Each instance independently has a CONFLICT_PROBABILITY
# chance of being a "self-report vs sensor" conflict case, applied uniformly
# across all 8 archetypes (사용자 확정, 2026-08-07) — previously this was
# archetype-level (A2 = 20대 여성 commuter only, 100%), which confounded the
# conflict pattern with that one archetype's age/gender/lifestyle. Applying
# the same probability to every archetype removes that confound without
# requiring any (unsupported) claim that the rate differs by demographic.
#
# CONFLICT_PROBABILITY=0.20: no direct evidence exists for plant-care
# self-report accuracy specifically (no literature found on this domain).
# Grounded by analogy on physical-activity self-report vs accelerometer
# research, where self-report/objective discordance is common and often
# much larger than 20% (e.g. ~75% self-reported meeting PA guidelines vs
# ~19% by accelerometer; self-report positive predictive value as low as
# 15.4% in one study). 20% was chosen as a deliberately conservative
# (lower) rate relative to that analogous literature, since plant-care
# regularity is a different, likely lower-stakes behavior with less
# social-desirability pressure than physical activity self-report.
# Source: Cadmus-Bertram et al., "Individual Characteristics Associated
# with Mismatches between Self-Reported and Accelerometer-Measured
# Physical Activity" (PMC4053373,
# https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4053373/); see also
# PubMed 27514368 (mPED trial). (사용자 확정, 2026-08-07)
CONFLICT_LABEL = "self-report vs sensor"
CONFLICT_PROBABILITY = 0.20
CONFLICT_BIAS = {
    CONFLICT_LABEL: 0.30,  # self-report inflated relative to sensor tau
}
CONFLICT_SELF_REPORT_SIGMA = 0.3  # noise sd for conflict instances
SELF_REPORT_SIGMA = 0.2  # noise sd for non-conflict instances

# Probability an instance keeps its archetype's categorical value for
# occupation_type/mortality_rate/motivation_type; otherwise a value is drawn
# uniformly from all distinct values seen across archetypes. gender is always
# fixed; housing_type is NOT subject to this — it is age-conditioned instead
# (see AGE_HOUSING_DISTRIBUTION in build_archetype_config.py).
CATEGORICAL_STAY_PROB = 0.7

# Environment expansion for the persona -> plant recommendation dataset
# (사용자 확정, 2026-08-24: 반려견 여부 2 x 광도 3 = 6, x 기존 인스턴스 1000개
# = 6000). 광도 3단계는 새로 값을 정하지 않고 data/final_plant_database_02.csv의
# lighttdemanddoCodeNm 표기를 그대로 재사용(사용자 확정, "식물 데이터 광도 기준").
DOG_OWNER_VALUES = ["있음", "없음"]
LIGHT_LEVELS = [
    "낮은 광도(300~800 Lux)",
    "중간 광도(800~1,500 Lux)",
    "높은 광도(1,500~10,000 Lux)",
]
N_ENV_PER_INSTANCE = len(DOG_OWNER_VALUES) * len(LIGHT_LEVELS)  # 6

# Train/val/test split for the persona -> plant preference dataset. Split at
# the instance_id level (not row level) — each of the ~1000 base instances
# has 6 duplicated environment rows, so a row-level random split would leak
# the same person's other environments across train/val/test.
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15  # = 1 - TRAIN_RATIO - VAL_RATIO

# Baseline ranking model (structured-variable input, score_* regression target)
RF_N_ESTIMATORS = 300
