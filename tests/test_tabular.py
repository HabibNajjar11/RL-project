"""Tabular TD targets, terminal handling, Dyna-Q model and discretization."""
import numpy as np
import pytest

from tabular import ALGOS, SampleModel, TabularAgent, eps_greedy_probs, td_target, train

Q_NEXT = np.array([1.0, 5.0, 2.0])
Q_OTHER = np.array([10.0, -1.0, 3.0])


@pytest.mark.parametrize("algo", ALGOS)
def test_terminal_target_is_reward_only(algo):
    """Cure, toxicity and timeout transitions must not bootstrap."""
    y = td_target(algo, r=-7.5, terminal=True, gamma=0.99, q_next=Q_NEXT, a_next=0, eps=0.1, q_eval=Q_OTHER)
    assert y == -7.5


def test_q_learning_target():
    assert td_target("QL", 1.0, False, 0.9, q_next=Q_NEXT) == pytest.approx(1.0 + 0.9 * 5.0)
    assert td_target("DynaQ", 1.0, False, 0.9, q_next=Q_NEXT) == pytest.approx(1.0 + 0.9 * 5.0)


def test_sarsa_target_uses_next_action():
    assert td_target("SARSA", 1.0, False, 0.9, q_next=Q_NEXT, a_next=2) == pytest.approx(1.0 + 0.9 * 2.0)


def test_expected_sarsa_target():
    eps = 0.3
    pi = np.array([0.1, 0.8, 0.1])  # eps/3 each, + (1-eps) on the greedy action 1
    assert np.allclose(eps_greedy_probs(Q_NEXT, eps), pi)
    assert td_target("ExpSARSA", 1.0, False, 0.9, q_next=Q_NEXT, eps=eps) == pytest.approx(1.0 + 0.9 * pi @ Q_NEXT)


def test_double_q_selects_with_one_table_evaluates_with_other():
    # argmax of Q_NEXT is action 1; the other table values it at -1
    assert td_target("DoubleQL", 1.0, False, 0.9, q_next=Q_NEXT, q_eval=Q_OTHER) == pytest.approx(1.0 - 0.9)


def test_sample_model_keeps_terminal_flag_and_capacity():
    m = SampleModel(k=3, seed=0)
    s, s2 = (1, 2), (3, 4)
    m.add(s, 0, -10.0, s2, True)
    assert m.sample() == (s, 0, -10.0, s2, True)
    for i in range(5):
        m.add(s, 1, float(i), s2, False)
    assert len(m.outcomes[s + (1,)]) == 3 and [o[0] for o in m.outcomes[s + (1,)]] == [2.0, 3.0, 4.0]
    for _ in range(50):  # every sampled transition keeps the flag it was stored with
        _, a, r, _, term = m.sample()
        assert term == (a == 0)


def test_one_step_task_learns_exact_rewards():
    """With a 1-day horizon every transition is terminal, so alpha=1 Q-values equal the rewards."""
    from chemo_env import ChemoEnv
    kw = dict(horizon=1, patient_variability=0.0)
    for algo in ("QL", "SARSA", "ExpSARSA", "DynaQ"):
        agent = train(algo, episodes=300, seed=0, env_kwargs=kw, alpha=1.0, explore_frac=0.5, eps_end=1.0)
        env = ChemoEnv(**kw)
        obs, _ = env.reset(seed=0)
        cell = agent.cell(obs)
        for a in range(3):
            env.reset(seed=0)
            _, r, term, _, _ = env.step(a)
            assert term
            assert agent.Q[cell + (a,)] == pytest.approx(r), (algo, a)


@pytest.mark.parametrize("grid", ["coarse", "base", "fine"])
def test_discretization_and_save_load(tmp_path, grid):
    agent = TabularAgent("full", 3, grid)
    agent.Q[...] = np.random.default_rng(0).normal(size=agent.Q.shape)
    obs = np.array([-0.5, 0.7, 1.0, 0.3], dtype=np.float32)
    assert all(0 <= c < n for c, n in zip(agent.cell(obs), agent.Q.shape))
    agent.save(tmp_path / "a.npz")
    back = TabularAgent.load(tmp_path / "a.npz")
    assert back.grid == grid and np.array_equal(back.Q, agent.Q)
    assert back.predict(obs)[0] == agent.predict(obs)[0]
