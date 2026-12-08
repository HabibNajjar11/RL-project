"""Dynamic-programming reference (Lecture 3): finite-horizon value iteration on the KNOWN
model of each test patient.

This is not a learning agent. It is told the patient's true parameters, which no RL agent
sees, and plans with them. It therefore estimates how well any policy could do on each
patient, i.e. the price RL pays for learning model-free from a population.

Method
  * State grid over (log10 T, N, C): 61 x 41 x 23 points on [-3, 0] x [0.5, 1] x [0, 2.2].
  * For every grid point and dose, one day of the exact ODE (RK4) gives the next state and
    the exact reward; toxicity / cure end the episode exactly as in ChemoEnv.
  * Backward induction (Bellman optimality equation, finite horizon H = 90):
        V_H(s) = 0 (the timeout penalty is part of the last reward)
        Q_t(s,a) = r(s,a) + gamma * V_{t+1}(s')     (s' non-terminal; multilinear interpolation)
        V_t(s) = max_a Q_t(s,a)
  * Acting: in the real simulator, every day each dose is simulated exactly for one day and
    scored with r + gamma * V_{t+1}(s'); the best one is given (one-step lookahead on V).

Usage: python dp_oracle.py --exp E1      (writes results/<exp>_dp_per_patient.csv)
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from baselines import run_policy
from chemo_env import ChemoEnv
from experiments import EXPERIMENTS, N_TEST, TEST_SEED0

X = np.linspace(-3.0, 0.0, 61)     # log10 T
NN = np.linspace(0.5, 1.0, 41)     # healthy cells
CC = np.linspace(0.0, 2.2, 23)     # drug


def rk4_day(T, N, C, u, p, substeps=20):
    """Vectorized copy of ChemoEnv._integrate_day."""
    h = 1.0 / substeps

    def f(T, N, C):
        kill = 1.0 - np.exp(-C)
        return (p["r_T"] * T * (1 - T) - p["a_T"] * kill * T,
                p["r_N"] * N * (1 - N) - p["a_N"] * kill * N,
                u - p["gamma"] * C)

    for _ in range(substeps):
        k1 = f(T, N, C)
        k2 = f(*(y + 0.5 * h * k for y, k in zip((T, N, C), k1)))
        k3 = f(*(y + 0.5 * h * k for y, k in zip((T, N, C), k2)))
        k4 = f(*(y + h * k for y, k in zip((T, N, C), k3)))
        T, N, C = (y + h / 6 * (a + 2 * b + 2 * c + d)
                   for y, a, b, c, d in zip((T, N, C), k1, k2, k3, k4))
        T = np.maximum(T, 1e-12)
    return T, N, C


def to_index(x, N, C):
    """Continuous state -> fractional grid coordinates for map_coordinates."""
    return np.stack([(x - X[0]) / (X[1] - X[0]),
                     (N - NN[0]) / (NN[1] - NN[0]),
                     (C - CC[0]) / (CC[1] - CC[0])])


def step_outcome(env, x, T2, N2, C2, u, last_day):
    """Reward and continuation flag of one day, exactly as in ChemoEnv.step."""
    x2 = np.log10(T2)
    r = (x - x2) - env.dose_cost * u
    tox = N2 < env.N_min
    cure = ~tox & (T2 < env.cure_level)
    r = r - env.fail_penalty * tox + env.cure_bonus * cure
    cont = ~(tox | cure)
    if last_day:
        r = r - 3.0 * np.maximum(x2 + 3.0, 0) * cont
        cont = np.zeros_like(cont)
    return r, cont, x2


def solve(env, p, gamma=0.99):
    """Backward induction; returns V[t] on the grid for t = 0..H (V[H] = 0)."""
    xg, ng, cg = np.meshgrid(X, NN, CC, indexing="ij")
    H = env.horizon
    nxt = []
    for u in env.doses:
        T2, N2, C2 = rk4_day(10.0 ** xg, ng, cg, u, p)
        nxt.append((T2, N2, C2, u))
    V = [None] * (H + 1)
    V[H] = np.zeros_like(xg)
    for t in range(H - 1, -1, -1):
        Qs = []
        for T2, N2, C2, u in nxt:
            r, cont, x2 = step_outcome(env, xg, T2, N2, C2, u, t + 1 == H)
            v2 = map_coordinates(V[t + 1], to_index(x2, N2, C2), order=1, mode="nearest")
            Qs.append(r + gamma * cont * v2)
        V[t] = np.max(Qs, axis=0)
    return V


def make_policy(env, V, gamma=0.99):
    """One-step lookahead on V with the exact simulator (env must be the full-state ChemoEnv)."""
    def policy(obs, t):
        T, N, C = env.state
        x = np.log10(max(T, 1e-12))
        best, best_q = 0, -np.inf
        for a, u in enumerate(env.doses):
            T2, N2, C2 = rk4_day(np.array(T), np.array(N), np.array(C), u, env.p)
            r, cont, x2 = step_outcome(env, x, T2, N2, C2, u, env.t + 1 == env.horizon)
            v2 = map_coordinates(V[env.t + 1], to_index(x2, N2, C2).reshape(3, 1), order=1, mode="nearest")[0]
            q = float(r + gamma * cont * v2)
            if q > best_q:
                best, best_q = a, q
        return best
    return policy


def run_patient(env, seed):
    env.reset(seed=seed)
    V = solve(env, env.p)
    return run_policy(env, make_policy(env, V), seed=seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="E1", choices=["E1", "E2"])
    ap.add_argument("--n", type=int, default=N_TEST)
    args = ap.parse_args()
    env = ChemoEnv(**EXPERIMENTS[args.exp])  # full state: the planner knows everything
    rows = []
    for i in range(args.n):
        tr = run_patient(env, TEST_SEED0 + i)
        rows.append(dict(patient=i, outcome=tr["outcome"], days=tr["days"],
                         drug=sum(tr["dose"]), min_healthy=min(tr["N"]), ret=tr["return"]))
        if i % 50 == 0:
            print(i, tr["outcome"], tr["days"], round(tr["return"], 2), flush=True)
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv(f"results/{args.exp}_dp_per_patient.csv", index=False)
    print(f"{args.exp} DP oracle: cure {100 * (df.outcome == 'cure').mean():.1f}%  "
          f"tox {100 * (df.outcome == 'toxicity').mean():.1f}%  return {df.ret.mean():.2f}")
