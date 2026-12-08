"""Tabular control on a discretized observation (Lectures 6 and 8).

Algorithms (all epsilon-greedy, step size alpha, discount gamma):
    QL        Q-learning           target r + gamma * max_a' Q(s', a')                    (off-policy)
    SARSA     Sarsa                target r + gamma * Q(s', a'),  a' ~ eps-greedy          (on-policy)
    ExpSARSA  Expected Sarsa       target r + gamma * sum_a' pi(a'|s') Q(s', a')
    DoubleQL  Double Q-learning    two tables; one selects argmax, the other evaluates it,
                                   which removes the maximisation bias of Q-learning
    DynaQ     Dyna-Q               Q-learning + `plan_steps` extra updates per real step on
                                   transitions sampled from a learned (sample) model

The Dyna-Q model stores, for every visited (s, a), the last `MODEL_K` observed outcomes
(r, s', terminal) and samples among them. Because each grid cell aggregates many true states,
the next cell is stochastic, so a single stored outcome (the textbook deterministic Dyna-Q
model) would be biased; a small empirical distribution is a cheap sample model.

Observation -> grid cell (full observation, E1/E2):
    log-tumor 12 bins over [-1, 0], healthy N 8 bins over [0.5, 1], drug C 6 bins over [0, 2],
    time 3 bins. Partial observation (E3) replaces C by days-since-scan (7 bins) and adds the
    previous dose (3 bins).

Usage: python tabular.py --algo QL --exp E1 --episodes 20000 --seed 0
"""
import argparse
import os
import random
from collections import defaultdict

import numpy as np

from chemo_env import ChemoEnv
from experiments import EXPERIMENTS

ALGOS = ("QL", "SARSA", "ExpSARSA", "DoubleQL", "DynaQ")
MODEL_K = 8

_LOGT = np.linspace(-1.0, 0.0, 13)[1:-1]
_N = np.linspace(0.5, 1.0, 9)[1:-1]
_TIME = np.linspace(0.0, 1.0, 4)[1:-1]
EDGES = {
    4: [_LOGT, _N, np.linspace(0.0, 2.0, 7)[1:-1], _TIME],
    5: [_LOGT, _N, (np.arange(1, 7) - 0.5) / 7, _TIME, np.array([0.25, 0.75])],
}


def discretize(obs):
    return tuple(int(np.digitize(o, e)) for o, e in zip(obs, EDGES[len(obs)]))


class TabularAgent:
    """Greedy policy over a Q-table (for Double Q-learning, the average of both tables)."""

    def __init__(self, obs_dim=4, n_actions=3, Q=None):
        shape = tuple(len(e) + 1 for e in EDGES[obs_dim])
        self.Q = np.zeros(shape + (n_actions,)) if Q is None else Q

    def predict(self, obs, deterministic=True):  # same interface as SB3 models
        return int(np.argmax(self.Q[discretize(obs)])), None

    def q_values(self, obs):
        return self.Q[discretize(obs)]

    def save(self, path):
        np.save(path, self.Q)

    @classmethod
    def load(cls, path):
        return cls(Q=np.load(path))


def train(algo="QL", episodes=20000, seed=0, exp="E1", alpha=0.1, gamma=0.99, eps_end=0.05,
          plan_steps=10, log_path=None):
    rng = np.random.default_rng(seed)
    prng = random.Random(seed)
    env = ChemoEnv(**EXPERIMENTS[exp])
    agent = TabularAgent(env.observation_space.shape[0], env.action_space.n)
    Q = agent.Q
    QB = np.zeros_like(Q) if algo == "DoubleQL" else None  # second table for Double Q
    nA = Q.shape[-1]
    model = defaultdict(list)  # Dyna-Q sample model: (s, a) -> [(r, s2, term), ...]
    keys = []                  # visited (s, a), for uniform sampling in planning

    def q_act(s):  # table(s) used for acting
        return Q[s] + QB[s] if QB is not None else Q[s]

    def eps_greedy(s, eps):
        return int(rng.integers(nA)) if rng.random() < eps else int(np.argmax(q_act(s)))

    def q_update(s, a, r, s2, term):  # one Q-learning backup (also used for Dyna planning)
        target = r + (0.0 if term else gamma * np.max(Q[s2]))
        Q[s + (a,)] += alpha * (target - Q[s + (a,)])

    log = []
    for ep in range(episodes):
        eps = max(eps_end, 1.0 - ep / (0.8 * episodes))
        obs, _ = env.reset(seed=int(rng.integers(1_000_000)))
        s = discretize(obs)
        a = eps_greedy(s, eps)
        done, ret, steps = False, 0.0, 0
        while not done:
            obs, r, term, trunc, _ = env.step(a)
            s2 = discretize(obs)
            a2 = eps_greedy(s2, eps)
            if algo in ("QL", "DynaQ"):
                q_update(s, a, r, s2, term)
            elif algo == "SARSA":
                target = r + (0.0 if term else gamma * Q[s2 + (a2,)])
                Q[s + (a,)] += alpha * (target - Q[s + (a,)])
            elif algo == "ExpSARSA":
                pi = np.full(nA, eps / nA)
                pi[np.argmax(Q[s2])] += 1.0 - eps
                target = r + (0.0 if term else gamma * pi @ Q[s2])
                Q[s + (a,)] += alpha * (target - Q[s + (a,)])
            elif algo == "DoubleQL":
                A_, B_ = (Q, QB) if rng.random() < 0.5 else (QB, Q)
                target = r + (0.0 if term else gamma * B_[s2 + (int(np.argmax(A_[s2])),)])
                A_[s + (a,)] += alpha * (target - A_[s + (a,)])
            if algo == "DynaQ":
                k = s + (a,)
                if not model[k]:
                    keys.append(k)
                outs = model[k]
                outs.append((r, s2, term))
                if len(outs) > MODEL_K:
                    outs.pop(0)
                for _ in range(plan_steps):
                    pk = keys[prng.randrange(len(keys))]
                    pr, ps2, pterm = prng.choice(model[pk])
                    q_update(pk[:-1], pk[-1], pr, ps2, pterm)
            s, a, done = s2, a2, term or trunc
            ret += r
            steps += 1
        log.append((ep, steps, ret))
    if QB is not None:
        agent.Q = (Q + QB) / 2  # average of the two estimates (same greedy policy)
    if log_path:
        np.savetxt(log_path, np.array(log), delimiter=",", header="episode,length,return", comments="")
    return agent


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=ALGOS, default="QL")
    p.add_argument("--episodes", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exp", choices=list(EXPERIMENTS), default="E1")
    p.add_argument("--plan-steps", type=int, default=10, help="Dyna-Q planning updates per real step")
    args = p.parse_args()
    os.makedirs(f"models/{args.exp}", exist_ok=True)
    os.makedirs(f"logs/{args.exp}", exist_ok=True)
    tag = f"{args.exp}/{args.algo}_s{args.seed}"
    agent = train(args.algo, args.episodes, args.seed, args.exp, plan_steps=args.plan_steps,
                  log_path=f"logs/{tag}.csv")
    agent.save(f"models/{tag}.npy")
    print("saved", tag)
