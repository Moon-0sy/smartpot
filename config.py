N_ARCHETYPES = 8
N_CONDITIONS = 3
N_REPEATS = 10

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
# transform of it. Conflict archetypes additionally get a per-conflict-type
# bias (mean shift) on top of tau before the noise is applied; non-conflict
# archetypes get only measurement noise around tau. (사용자 확정, 2026-08-06)
CONFLICT_BIAS = {
    "self-report vs sensor": 0.30,  # self-report inflated relative to sensor tau
}
CONFLICT_SELF_REPORT_SIGMA = 0.3  # noise sd for conflict archetypes
SELF_REPORT_SIGMA = 0.2  # noise sd for non-conflict archetypes

# Probability an instance keeps its archetype's categorical value for
# occupation_type/mortality_rate/motivation_type; otherwise a value is drawn
# uniformly from all distinct values seen across archetypes. gender is always
# fixed; housing_type is NOT subject to this — it is age-conditioned instead
# (see AGE_HOUSING_DISTRIBUTION in build_archetype_config.py).
CATEGORICAL_STAY_PROB = 0.7
