"""Tabular control on a discretized observation (Lectures 6 and 8).

Algorithms (all epsilon-greedy, step size alpha, discount gamma):
    QL        Q-learning           target r + gamma * max_a' Q(s', a')                    (off-policy)
    SARSA     Sarsa                target r + gamma * Q(s', a'),  a' ~ eps-greedy          (on-policy)
    ExpSARSA  Expected Sarsa       target r + gamma * sum_a' pi(a'|s') Q(s', a')
    DoubleQL  Double Q-learning    two tables; one selects argmax, the other evaluates it,
                                   which removes the maximisation bias of Q-learning
    DynaQ     Dyna-Q               Q-learning + `plan_steps` extra updates per real step on
                                   transitions sampled from a learned (sample) model

Terminal transitions (cure, toxicity and the end of the 90-day course) never bootstrap:
the target is the observed reward only. `td_target` implements every target in one place
and `SampleModel` stores the terminal flag with each transition, so planning updates
respect it too (both are unit-tested in tests/).

The Dyna-Q model keeps, for every visited (s, a), the last `MODEL_K` observed outcomes
(r, s', terminal) and samples among them. Because each grid cell aggregates many true states,
the next cell is stochastic, so a single stored outcome (the textbook deterministic Dyna-Q
model) would be biased; a small empirical distribution is a cheap sample model.

Hyperparameters (tuned in tune.py --algo TAB): step size alpha, final epsilon, the fraction of
training over which epsilon decays, and the grid resolution:
    grid      log-tumour [-1,0]   healthy N [0.5,1]   drug C [0,2]   time [0,1]
    coarse          8                  6                  4              3
    base           12                  8                  6              3
    fine           16                 12                  8              4
Partial observation (E3) replaces the drug bins by 7 days-since-scan bins and adds 3
previous-dose bins. The published model of E4 adds an immune-cell axis (same number of bins as the
drug axis, over [0, 1.5]); its healthy-cell axis covers [0.6, 1] because toxicity is N < 0.63.

Usage: python tabular.py --algo QL --exp E1 --episodes 15000 --seed 0 [--config tuning/best_TAB_E1.json]
"""
import argparse
import json
import os
import random
from collections import defaultdict

import numpy as np

from chemo_env import make_chemo_env
from experiments import EXPERIMENTS

ALGOS = ("QL", "SARSA", "ExpSARSA", "DoubleQL", "DynaQ")
MODEL_K = 8
GRIDS = {"coarse": (8, 6, 4, 3), "base": (12, 8, 6, 3), "fine": (16, 12, 8, 4)}
DEFAULTS = dict(alpha=0.1, gamma=0.99, eps_end=0.05, explore_frac=0.8, grid="base")


def _inner(lo, hi, n):
    """Inner edges that split [lo, hi] into n equal bins (values outside go to the end bins)."""
    return np.linspace(lo, hi, n + 1)[1:-1]


def make_edges(layout, grid="base"):
    nT, nN, nC, nt = GRIDS[grid]
    logT, t = _inner(-1.0, 0.0, nT), _inner(0.0, 1.0, nt)
    if layout == "full":     # E1/E2: [logT/3, N, C, t/H]
        return [logT, _inner(0.5, 1.0, nN), _inner(0.0, 2.0, nC), t]
    if layout == "partial":  # E3: [scan logT/3, N_meas, days since scan / 7, t/H, previous dose]
        return [logT, _inner(0.5, 1.0, nN), (np.arange(1, 7) - 0.5) / 7, t, np.array([0.25, 0.75])]
    if layout == "pillis":   # E4: [logT/3, N, I, C, t/H]
        return [logT, _inner(0.6, 1.0, nN), _inner(0.0, 1.5, nC), _inner(0.0, 1.2, nC), t]
    raise ValueError(layout)


class TabularAgent:
    """Greedy policy over a Q-table (for Double Q-learning, the average of both tables)."""

    def __init__(self, layout="full", n_actions=3, grid="base", Q=None):
        self.grid, self.layout = grid, layout
        self.obs_dim = {"full": 4}.get(layout, 5)
        self.edges = make_edges(layout, grid)
        shape = tuple(len(e) + 1 for e in self.edges)
        self.Q = np.zeros(shape + (n_actions,)) if Q is None else Q

    def cell(self, obs):
        return tuple(int(np.digitize(o, e)) for o, e in zip(obs, self.edges))

    def predict(self, obs, deterministic=True):  # same interface as SB3 models
        return int(np.argmax(self.Q[self.cell(obs)])), None

    def q_values(self, obs):
        return self.Q[self.cell(obs)]

    def save(self, path):
        np.savez(path, Q=self.Q, grid=self.grid, layout=self.layout)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        layout = str(d["layout"]) if "layout" in d else {4: "full", 5: "partial"}[int(d["obs_dim"])]
        return cls(layout, d["Q"].shape[-1], str(d["grid"]), Q=d["Q"])


# ---------------------------------------------------------------- targets and model
def eps_greedy_probs(q, eps):
    pi = np.full(len(q), eps / len(q))
    pi[int(np.argmax(q))] += 1.0 - eps
    return pi


def td_target(algo, r, terminal, gamma, q_next=None, a_next=None, eps=0.0, q_eval=None):
    """One-step TD target of each tabular algorithm.

    q_next : Q(s', .) of the table being updated; a_next: next action (Sarsa);
    q_eval : the OTHER table's Q(s', .) (Double Q-learning: select with q_next, evaluate with q_eval).
    A terminal transition returns r: nothing is bootstrapped beyond a terminal state.
    """
    if terminal:
        return float(r)
    if algo in ("QL", "DynaQ"):
        return r + gamma * float(np.max(q_next))
    if algo == "SARSA":
        return r + gamma * float(q_next[a_next])
    if algo == "ExpSARSA":
        return r + gamma * float(eps_greedy_probs(q_next, eps) @ q_next)
    if algo == "DoubleQL":
        return r + gamma * float(q_eval[int(np.argmax(q_next))])
    raise ValueError(algo)


class SampleModel:
    """Dyna-Q sample model: (s, a) -> last MODEL_K outcomes (r, s', terminal)."""

    def __init__(self, k=MODEL_K, seed=0):
        self.k, self.outcomes, self.keys = k, defaultdict(list), []
        self.rng = random.Random(seed)

    def add(self, s, a, r, s2, terminal):
        key = s + (a,)
        if not self.outcomes[key]:
            self.keys.append(key)
        outs = self.outcomes[key]
        outs.append((r, s2, bool(terminal)))
        if len(outs) > self.k:
            outs.pop(0)

    def sample(self):
        key = self.keys[self.rng.randrange(len(self.keys))]
        r, s2, terminal = self.rng.choice(self.outcomes[key])
        return key[:-1], key[-1], r, s2, terminal


# ---------------------------------------------------------------- training
def train(algo="QL", episodes=15000, seed=0, exp="E1", env_kwargs=None, alpha=0.1, gamma=0.99,
          eps_end=0.05, explore_frac=0.8, grid="base", plan_steps=10, log_path=None):
    rng = np.random.default_rng(seed)
    env = make_chemo_env(**(env_kwargs if env_kwargs is not None else EXPERIMENTS[exp]))
    agent = TabularAgent(env.obs_layout, env.action_space.n, grid)
    Q = agent.Q
    QB = np.zeros_like(Q) if algo == "DoubleQL" else None  # second table for Double Q
    nA = Q.shape[-1]
    model = SampleModel(seed=seed) if algo == "DynaQ" else None

    def eps_greedy(s, eps):
        q = Q[s] + QB[s] if QB is not None else Q[s]
        return int(rng.integers(nA)) if rng.random() < eps else int(np.argmax(q))

    log = []
    for ep in range(episodes):
        eps = max(eps_end, 1.0 - ep / (explore_frac * episodes))
        obs, _ = env.reset(seed=int(rng.integers(1_000_000)))
        s = agent.cell(obs)
        a = eps_greedy(s, eps)
        done, ret, steps = False, 0.0, 0
        while not done:
            obs, r, term, trunc, _ = env.step(a)
            s2 = agent.cell(obs)
            a2 = eps_greedy(s2, eps)
            if algo == "DoubleQL":
                A_, B_ = (Q, QB) if rng.random() < 0.5 else (QB, Q)
                y = td_target(algo, r, term, gamma, q_next=A_[s2], q_eval=B_[s2])
                A_[s + (a,)] += alpha * (y - A_[s + (a,)])
            else:
                y = td_target(algo, r, term, gamma, q_next=Q[s2], a_next=a2, eps=eps)
                Q[s + (a,)] += alpha * (y - Q[s + (a,)])
            if model is not None:
                model.add(s, a, r, s2, term)
                for _ in range(plan_steps):
                    ps, pa, pr, ps2, pterm = model.sample()
                    py = td_target("QL", pr, pterm, gamma, q_next=Q[ps2])
                    Q[ps + (pa,)] += alpha * (py - Q[ps + (pa,)])
            s, a, done = s2, a2, term or trunc
            ret += r
            steps += 1
        log.append((ep, steps, ret))
    if QB is not None:
        agent.Q = (Q + QB) / 2  # average of the two estimates (same greedy policy)
    if log_path:
        np.savetxt(log_path, np.array(log), delimiter=",", header="episode,length,return", comments="")
    return agent


def load_config(path=None):
    cfg = dict(DEFAULTS)
    if path:
        with open(path) as f:
            cfg.update(json.load(f))
    return cfg


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=ALGOS, default="QL")
    p.add_argument("--episodes", type=int, default=15000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exp", choices=list(EXPERIMENTS), default="E1")
    p.add_argument("--config", default=None, help="JSON with alpha, eps_end, explore_frac, grid")
    p.add_argument("--plan-steps", type=int, default=10, help="Dyna-Q planning updates per real step")
    args = p.parse_args()
    cfg = load_config(args.config)
    os.makedirs(f"models/{args.exp}", exist_ok=True)
    os.makedirs(f"logs/{args.exp}", exist_ok=True)
    tag = f"{args.exp}/{args.algo}_s{args.seed}"
    agent = train(args.algo, args.episodes, args.seed, args.exp, plan_steps=args.plan_steps,
                  log_path=f"logs/{tag}.csv", **cfg)
    agent.save(f"models/{tag}.npz")
    from runinfo import write_runinfo
    write_runinfo(f"models/{tag}.json", algo=args.algo, exp=args.exp, seed=args.seed,
                  episodes=args.episodes, config=cfg)
    print("saved", tag)
