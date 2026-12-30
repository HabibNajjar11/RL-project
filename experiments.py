"""Experiment settings (keyword arguments for make_chemo_env) and patient splits."""

EXPERIMENTS = {
    # E1: full observation, moderate patient variability (+-20%)
    "E1": dict(patient_variability=0.2),
    # E2: full observation, wide patient variability (+-40%)
    "E2": dict(patient_variability=0.4),
    # E3: same patients as E2, partial observation (weekly noisy scan, noisy blood count, hidden drug)
    "E3": dict(patient_variability=0.4, scan_every=7, scan_noise=0.1, blood_noise=0.02, hide_drug=True),
    # E4: published de Pillis-Radunskaya model (pillis_env.py), every parameter +-10%
    "E4": dict(model="pillis", patient_variability=0.1),
}
HIST = 7  # days of observation history stacked for the "-hist" agents

# Patient (env-seed) sets
VAL_SEED0, N_VAL = 5_000, 50       # validation patients, used only for tuning
TEST_SEED0, N_TEST = 10_000, 300   # test patients, used for every reported number
