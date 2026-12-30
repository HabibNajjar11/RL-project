"""DP planner, agent-state wrapper and Double DQN target."""
import numpy as np
import pytest
import torch

import dp_oracle as dp
from agents import DDQN, make_env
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
    i, j, k = 40, 30, 5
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


def test_double_dqn_target_uses_online_argmax(monkeypatch):
    from stable_baselines3.common.logger import configure
    import agents

    env = ChemoEnv()
    model = DDQN("MlpPolicy", env, learning_starts=0, buffer_size=100, batch_size=4, device="cpu", seed=0)
    obs, _ = env.reset(seed=0)
    for _ in range(8):
        a = env.action_space.sample()
        nobs, r, term, trunc, info = env.step(a)
        model.replay_buffer.add(obs, nobs, np.array([a]), np.array([r]), np.array([term]), [info])
        obs = nobs
    # online network prefers action 0, target network prefers action 2
    with torch.no_grad():
        for net, bias in ((model.q_net, [3.0, 0.0, 0.0]), (model.q_net_target, [1.0, 0.0, 5.0])):
            net.q_net[-1].weight.zero_()
            net.q_net[-1].bias.copy_(torch.tensor(bias))
    data = model.replay_buffer.sample(4)
    model.replay_buffer.sample = lambda *a, **k: data
    seen = []
    loss = agents.F.smooth_l1_loss
    monkeypatch.setattr(agents.F, "smooth_l1_loss", lambda cur, tgt: seen.append(tgt) or loss(cur, tgt))
    model.set_logger(configure(None, []))
    model.train(gradient_steps=1, batch_size=4)
    assert torch.allclose(seen[0], data.rewards + model.gamma * 1.0)
