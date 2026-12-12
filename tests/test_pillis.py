"""Published benchmark model (E4): parameters, published behaviour, terminal semantics."""
import numpy as np
import pytest

from baselines import BASELINES, run_policy
from chemo_env import make_chemo_env
from pillis_env import PILLIS_PARAMS
from tabular import TabularAgent


def test_parameters_match_published_table():
    """Padmanabhan et al. (2017), Table 1 (from de Pillis & Radunskaya 2003)."""
    assert PILLIS_PARAMS == dict(a1=0.2, a2=0.3, a3=0.1, b1=1.0, b2=1.0, c1=1.0, c2=0.5, c3=1.0, c4=1.0,
                                 d1=0.2, d2=1.0, r1=1.5, r2=1.0, s=0.33, alpha=0.3, rho=0.01)


def test_nominal_patient_behaviour():
    env = make_chemo_env(model="pillis")
    obs, _ = env.reset(seed=0)
    assert np.allclose(env.state, [0.2, 0.9, 0.005, 0.0])           # Ahn & Park (2011) initial state
    assert env.N_min == pytest.approx(0.63)                           # 70% of N0 (DTR-Bench)
    untreated = run_policy(env, BASELINES["No treatment"], seed=0)
    assert untreated["outcome"] == "toxicity"                         # the tumour destroys normal tissue
    treated = run_policy(env, BASELINES["Max dose"], seed=0)
    assert treated["outcome"] == "cure"                               # chemotherapy clears it


def test_timeout_terminal_and_layout():
    env = make_chemo_env(model="pillis", horizon=3)
    env.reset(seed=0)
    for _ in range(3):
        obs, r, term, trunc, info = env.step(1)
    assert term and not trunc and info["outcome"] == "timeout"
    assert env.observation_space.contains(obs) and env.obs_layout == "pillis"
    agent = TabularAgent("pillis", 3, "base")
    assert agent.Q.ndim == 6 and all(0 <= c < n for c, n in zip(agent.cell(obs), agent.Q.shape))
