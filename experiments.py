"""The experimental settings. Each maps to ChemoEnv keyword arguments."""

EXPERIMENTS = {
    # E1: full observation, moderate patient variability (+-20%)
    "E1": dict(patient_variability=0.2),
    # E2: full observation, wide patient variability (+-40%)
    "E2": dict(patient_variability=0.4),
    # E3: wide variability AND clinic-like partial observation:
    #     tumor scanned weekly with noise, noisy daily blood count, drug level hidden
    "E3": dict(patient_variability=0.4, scan_every=7, scan_noise=0.1, blood_noise=0.02, hide_drug=True),
    # E4: published benchmark model (de Pillis & Radunskaya 2003 / Padmanabhan et al. 2017 /
    #     DTR-Bench AhnChemoEnv), full state, every parameter +-10% (see pillis_env.py)
    "E4": dict(model="pillis", patient_variability=0.1),
}
HIST = 7  # days of observation history stacked for the "-hist" agents

# Disjoint patient (env-seed) sets
VAL_SEED0, N_VAL = 5_000, 50       # validation patients: hyperparameter tuning only
TEST_SEED0, N_TEST = 10_000, 300   # test patients: every reported number


def uses_history(label):
    """Runs whose label contains 'hist' see a stack of the last HIST observations."""
    return "hist" in label
