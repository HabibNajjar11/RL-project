"""Certainty-equivalent planner with online patient identification (Lectures 3 and 8).

Model-based counterpart of the model-free agents. It knows the *form* of the patient model
but not the patient's parameters, estimates them from the responses it has seen so far, and
plans with dynamic programming for the patient it currently believes it is treating.

Two structural results (Section 3.5 of the report) make this cheap:

  Proposition 1 (triangular dynamics) the tumour equation contains only (r_T, a_T) and the
      healthy-cell equation only (r_N, a_N). Identification therefore splits into two
      independent two-parameter least-squares problems instead of one four-parameter problem.
  Proposition 2 (dose trace)          the hidden drug level is a geometric trace of the agent's
      own past doses, so the planner can reconstruct C even when it is not observed.

Loop, once per day:
  1. append the observed transition to the history;
  2. refit (r_T, a_T) and (r_N, a_N) by least squares over all transitions so far;
  3. on the days in `resolve_days`, re-solve the finite-horizon DP for the current estimate;
  4. act greedily by one-step lookahead on that value function.

Usage: python identify.py --exp E2 [--n 300]
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import dp_oracle as dp
from chemo_env import ChemoEnv
from experiments import EXPERIMENTS, N_TEST, TEST_SEED0

RESOLVE_DAYS = (0, 2, 5, 10, 20, 40)   # days on which the DP is re-solved
BOUNDS = (0.5, 1.5)                    # multiplicative range searched for each parameter


def _step_pair(y0, u, grow, kill, gamma, C0, substeps=20):
    """One day of a single population y with its own (grow, kill), driven by the drug."""
    h = 1.0 / substeps
    y, C = float(y0), float(C0)
    for _ in range(substeps):
        def d(y_, C_):
            return grow * y_ * (1.0 - y_) - kill * (1.0 - np.exp(-C_)) * y_, u - gamma * C_
        k1 = d(y, C)
        k2 = d(y + 0.5 * h * k1[0], C + 0.5 * h * k1[1])
        k3 = d(y + 0.5 * h * k2[0], C + 0.5 * h * k2[1])
        k4 = d(y + h * k3[0], C + h * k3[1])
        y = y + h / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        C = C + h / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        y = max(y, 1e-12)
    return y


class CEPlanner:
    """Certainty-equivalent planner. Same interface as the other agents: predict(obs)."""

    def __init__(self, env_kwargs, resolve_days=RESOLVE_DAYS, log_fit=False):
        self.env = ChemoEnv(**env_kwargs)        # a private copy used only for planning
        self.base = dict(self.env.base_params)
        self.resolve_days = set(resolve_days)
        self.log_fit = log_fit
        self.fits = []
        self._new_episode()

    # ---------------------------------------------------------------- identification
    def _new_episode(self):
        self.hist = []                            # (T, N, C, dose, T_next, N_next)
        self.p_hat = dict(self.base)
        self.V = None
        self.prev = None

    def _fit_pair(self, which):
        """Least-squares fit of one (growth, kill) pair over the transitions seen so far."""
        g_key, k_key = ("r_T", "a_T") if which == "T" else ("r_N", "a_N")
        idx, nxt = (0, 4) if which == "T" else (1, 5)
        g0, k0 = self.base[g_key], self.base[k_key]
        rows = self.hist

        def resid(scale):
            out = []
            for r in rows:
                pred = _step_pair(r[idx], r[3], g0 * scale[0], k0 * scale[1],
                                  self.base["gamma"], r[2])
                obs = r[nxt]
                # fit the tumour on a log scale: it spans several orders of magnitude
                out.append(np.log10(max(pred, 1e-12)) - np.log10(max(obs, 1e-12))
                           if which == "T" else pred - obs)
            return np.asarray(out) * 100.0

        start = [self.p_hat[g_key] / g0, self.p_hat[k_key] / k0]
        sol = least_squares(resid, start, bounds=([BOUNDS[0]] * 2, [BOUNDS[1]] * 2),
                            xtol=1e-10, ftol=1e-10, max_nfev=60)
        self.p_hat[g_key], self.p_hat[k_key] = g0 * sol.x[0], k0 * sol.x[1]

    # ---------------------------------------------------------------- planning
    def _replan(self, day):
        self.env.p = dict(self.p_hat)
        self.V = dp.solve(self.env, self.p_hat)

    def _greedy(self, T, N, C, t):
        env, V = self.env, self.V
        env.p = dict(self.p_hat)
        x, best, best_q = np.log10(max(T, 1e-12)), 0, -np.inf
        for a, u in enumerate(env.doses):
            T2, N2, C2 = dp.rk4_day(np.array(T), np.array(N), np.array(C), u, self.p_hat)
            r, cont, x2 = dp.step_outcome(env, x, T2, N2, C2, u, t + 1 == env.horizon)
            v2 = dp.map_coordinates(V[min(t + 1, env.horizon)],
                                    dp.to_index(x2, N2, C2).reshape(3, 1), order=1,
                                    mode="nearest")[0]
            q = float(r + 0.99 * cont * v2)
            if q > best_q:
                best, best_q = a, q
        return best

    # ---------------------------------------------------------------- agent interface
    def predict(self, obs, deterministic=True):
        T, N, C = 10.0 ** (float(obs[0]) * 3.0), float(obs[1]), float(obs[2])
        t = int(round(float(obs[3]) * self.env.horizon))
        if t == 0:
            self._new_episode()
        elif self.prev is not None:
            pT, pN, pC, pu = self.prev
            self.hist.append((pT, pN, pC, pu, T, N))
            if len(self.hist) >= 2:                      # two transitions identify a pair
                self._fit_pair("T")
                self._fit_pair("N")
                if self.log_fit:
                    self.fits.append((t, dict(self.p_hat)))
        if self.V is None or t in self.resolve_days:
            self._replan(t)
        a = self._greedy(T, N, C, t)
        self.prev = (T, N, C, float(self.env.doses[a]))
        return a, None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="E2", choices=["E1", "E2"])
    ap.add_argument("--n", type=int, default=N_TEST)
    args = ap.parse_args()

    from baselines import run_policy
    env = ChemoEnv(**EXPERIMENTS[args.exp])
    agent = CEPlanner(EXPERIMENTS[args.exp])
    rows = []
    for i in range(args.n):
        tr = run_policy(env, None, seed=TEST_SEED0 + i, sb3_model=agent)
        rows.append(dict(patient=i, outcome=tr["outcome"], days=tr["days"],
                         drug=sum(tr["dose"]), min_healthy=min(tr["N"]), ret=tr["return"]))
        if i % 25 == 0:
            d = pd.DataFrame(rows)
            print(f"{i:4d}  cure {100 * (d.outcome == 'cure').mean():5.1f}%  "
                  f"tox {100 * (d.outcome == 'toxicity').mean():5.1f}%", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv(f"results/{args.exp}_ce_per_patient.csv", index=False)
    print(f"\n{args.exp} CE planner: cure {100 * (df.outcome == 'cure').mean():.1f}%  "
          f"tox {100 * (df.outcome == 'toxicity').mean():.1f}%  "
          f"drug {df.drug.mean():.1f}  return {df.ret.mean():.2f}")
