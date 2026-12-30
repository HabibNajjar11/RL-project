"""Numerical checks of the structural properties in Section 3.5 of the report."""
import numpy as np
import pytest

import dp_oracle as dp
from agents import make_env
from chemo_env import ChemoEnv
from experiments import EXPERIMENTS


def test_prop1_dynamics_are_decoupled():
    env = ChemoEnv()
    env.reset(seed=0)
    base = env._deriv(np.array([0.30, 0.90, 0.70]), 0.5)
    only_N_changed = env._deriv(np.array([0.30, 0.40, 0.70]), 0.5)
    only_T_changed = env._deriv(np.array([0.05, 0.90, 0.70]), 0.5)
    assert base[0] == only_N_changed[0], "dT/dt must not depend on N"
    assert base[1] == only_T_changed[1], "dN/dt must not depend on T"
    assert base[2] == only_N_changed[2] == only_T_changed[2], "dC/dt depends on the dose only"


def test_prop2_dose_trace_reconstructs_the_hidden_drug_level():
    """C_t = ((1 - e^-g)/g) * z_t  with  z_t = e^-g * z_{t-1} + u_{t-1}."""
    env = ChemoEnv(**EXPERIMENTS["E3"])
    g = env.base_params["gamma"]
    lam, scale = np.exp(-g), (1 - np.exp(-g)) / g
    rng = np.random.default_rng(0)
    worst = 0.0
    for ep in range(10):
        env.reset(seed=ep)
        z = 0.0
        for _ in range(90):
            a = int(rng.integers(3))
            env.step(a)
            z = lam * z + env.doses[a]
            worst = max(worst, abs(scale * z - env.state[2]))
    assert worst < 1e-6, f"trace should reconstruct C exactly, worst error {worst}"


def test_prop3_value_is_monotone():
    """Checks every fifth day of the nominal patient's value tables."""
    env = ChemoEnv()
    env.reset(seed=0)
    V = dp.solve(env, env.p)
    x = dp.X[:, None, None]
    for t in range(0, env.horizon, 5):
        W = V[t]
        assert (np.diff(W, axis=1) >= -1e-9).all(), f"V must not decrease in N (t={t})"
        assert (np.diff(W - x, axis=0) <= 1e-6).all(), f"V - log10(T) must not increase (t={t})"


@pytest.mark.parametrize("label,extra,expected", [
    ("A2C-drug", 1, "true drug level"),
    ("A2C-ident", 4, "true patient parameters"),
])
def test_information_ablation_states(label, extra, expected):
    plain = make_env(EXPERIMENTS["E3"])
    env = make_env(EXPERIMENTS["E3"], label)
    assert env.observation_space.shape[0] == plain.observation_space.shape[0] + extra
    obs, _ = env.reset(seed=3)
    assert env.observation_space.contains(obs), (expected, obs)
    base = env.unwrapped
    for _ in range(5):
        obs, *_ = env.step(2)
        assert env.observation_space.contains(obs)
    if label == "A2C-drug":
        assert obs[-1] == pytest.approx(base.state[2]), "must expose the true C"
    else:
        ratios = [base.p[k] / base.base_params[k] for k in ("r_T", "r_N", "a_T", "a_N")]
        assert np.allclose(obs[-4:], ratios), "must expose the true patient parameters"
