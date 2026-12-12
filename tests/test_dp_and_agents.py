"""DP planner, agent-state wrapper and Double DQN target."""
import numpy as np
import pytest
import torch

import dp_oracle as dp
from agents import DDQN, DoseTraceState, make_env
from chemo_env import ChemoEnv
from experiments import EXPERIMENTS


def test_vectorized_rk4_matches_env():
    env = ChemoEnv()
    env.reset(seed=0)
    env.state = np.array([0.2, 0.8, 0.7])
    T, N, C = dp.rk4_day(np.array(0.2), np.array(0.8), np.array(0.7), 1.0, env.p)
    env._integrate_day(1.0)
    assert np.allclose([T, N, C], env.state)


def test_last_day_value_is_one_step_reward():
    """V_{H-1}(s) = max_a r(s, a): nothing is bootstrapped past the horizon."""
    env = ChemoEnv()
    env.reset(seed=0)
    V = dp.solve(env, env.p)
    i, j, k = 40, 30, 5  # an arbitrary grid point
    x, n, c = dp.X[i], dp.NN[j], dp.CC[k]
    best = -np.inf
    for u in env.doses:
        T2, N2, C2 = dp.rk4_day(np.array(10.0 ** x), np.array(n), np.array(c), u, env.p)
        r, cont, _ = dp.step_outcome(env, x, T2, N2, C2, u, last_day=True)
        assert cont == 0
        best = max(best, float(r))
    assert V[env.horizon - 1][i, j, k] == pytest.approx(best)
    assert np.all(V[env.horizon] == 0)


def test_dp_cures_nominal_patient():
    env = ChemoEnv()
    tr = dp.run_patient(env, seed=0)
    assert tr["outcome"] == "cure"


def test_dose_trace_agent_state():
    env = make_env(EXPERIMENTS["E3"], "A2C-trace")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (7,) and obs[5] == 0.0
    obs, *_ = env.step(2)          # full dose -> trace 1
    assert obs[5] == pytest.approx(1.0)
    obs, *_ = env.step(0)          # no dose -> decays by 0.6
    assert obs[5] == pytest.approx(0.6)
    obs, *_ = env.step(1)          # half dose -> 0.6*0.6 + 0.5
    assert obs[5] == pytest.approx(0.86)


def test_double_dqn_target_uses_online_argmax():
    env = ChemoEnv()
    model = DDQN("MlpPolicy", env, learning_starts=0, buffer_size=1000, batch_size=4, device="cpu", seed=0)
    obs, _ = env.reset(seed=0)
    for _ in range(8):  # fill the buffer with a few transitions
        a = env.action_space.sample()
        nobs, r, term, trunc, info = env.step(a)
        model.replay_buffer.add(obs, nobs, np.array([a]), np.array([r]), np.array([term]), [info])
        obs = nobs if not term else env.reset()[0]
    data = model.replay_buffer.sample(4)
    with torch.no_grad():
        a_star = model.q_net(data.next_observations).argmax(1, keepdim=True)
        expected = data.rewards + (1 - data.dones) * model.gamma * model.q_net_target(data.next_observations).gather(1, a_star)
        dqn = data.rewards + (1 - data.dones) * model.gamma * model.q_net_target(data.next_observations).max(1, keepdim=True)[0]
    assert torch.all(expected <= dqn + 1e-6)  # the double target never exceeds the max target
    from stable_baselines3.common.logger import configure
    model.set_logger(configure(None, []))
    model.train(gradient_steps=1, batch_size=4)  # the overridden training step runs
