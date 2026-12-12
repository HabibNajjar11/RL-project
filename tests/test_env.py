"""Environment: dynamics, reward, terminal outcomes, observation bounds, reproducibility."""
import numpy as np
import pytest

from chemo_env import ChemoEnv
from experiments import EXPERIMENTS


def run(env, action, seed=0):
    env.reset(seed=seed)
    steps = []
    while True:
        T_prev = env.state[0]
        obs, r, term, trunc, info = env.step(action)
        steps.append((T_prev, obs, r, term, trunc, info))
        if term or trunc:
            return steps


def test_timeout_is_terminal_not_truncated():
    """Day 90 ends the task: terminated=True, truncated=False, residual-tumour penalty applied."""
    env = ChemoEnv()
    steps = run(env, action=0)  # no treatment: neither cure nor toxicity
    T_prev, _, r, term, trunc, info = steps[-1]
    assert len(steps) == env.horizon == 90
    assert term is True and trunc is False and info["outcome"] == "timeout"
    expected = np.log10(T_prev) - np.log10(info["T"]) - 3.0 * (np.log10(info["T"]) + 3.0)
    assert r == pytest.approx(expected)
    assert all(not s[3] and not s[4] for s in steps[:-1])  # nothing ends earlier


def test_toxicity_terminal_with_penalty():
    env = ChemoEnv()
    steps = run(env, action=2)  # max dose every day poisons the nominal patient
    T_prev, _, r, term, trunc, info = steps[-1]
    assert term and not trunc and info["outcome"] == "toxicity" and info["N"] < env.N_min
    assert r == pytest.approx(np.log10(T_prev) - np.log10(info["T"]) - env.dose_cost * 1.0 - env.fail_penalty)


def test_cure_terminal_with_bonus():
    env = ChemoEnv(params=dict(r_T=0.1, r_N=0.3, a_T=5.0, a_N=0.01, gamma=0.5))  # very drug-sensitive tumour
    steps = run(env, action=2)
    T_prev, _, r, term, trunc, info = steps[-1]
    assert term and not trunc and info["outcome"] == "cure" and info["T"] < env.cure_level
    assert r == pytest.approx(np.log10(T_prev) - np.log10(info["T"]) - env.dose_cost + env.cure_bonus)


def test_dose_cost_and_log_reward():
    env = ChemoEnv()
    env.reset(seed=1)
    T0 = env.state[0]
    _, r, *_ , info = env.step(1)
    assert r == pytest.approx(np.log10(T0) - np.log10(info["T"]) - 0.05 * 0.5)


@pytest.mark.parametrize("exp", ["E1", "E2", "E3"])
def test_observations_in_space(exp):
    env = ChemoEnv(**EXPERIMENTS[exp])
    rng = np.random.default_rng(0)
    for ep in range(20):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            assert env.observation_space.contains(obs), obs
            obs, _, term, trunc, _ = env.step(int(rng.integers(3)))
            done = term or trunc


def test_reproducible_patients_and_trajectories():
    a, b = ChemoEnv(**EXPERIMENTS["E3"]), ChemoEnv(**EXPERIMENTS["E3"])
    oa, ia = a.reset(seed=123)
    ob, ib = b.reset(seed=123)
    assert ia["params"] == ib["params"] and np.array_equal(oa, ob)
    for t in range(30):
        ra, rb = a.step(t % 3), b.step(t % 3)
        assert np.array_equal(ra[0], rb[0]) and ra[1] == rb[1]


def test_patient_variability_range():
    env = ChemoEnv(patient_variability=0.4)
    for s in range(50):
        _, info = env.reset(seed=s)
        for k in ("r_T", "r_N", "a_T", "a_N"):
            ratio = info["params"][k] / env.base_params[k]
            assert 0.6 <= ratio <= 1.4
        assert info["params"]["gamma"] == env.base_params["gamma"]
