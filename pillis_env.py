"""Published benchmark model for experiment E4: the four-population tumour-immune
chemotherapy model of de Pillis & Radunskaya (2003), in the form and with the parameter
values used by Padmanabhan, Meskin & Haddad (2017, Table 1) and by the DTR-Bench
`AhnChemoEnv` benchmark (Luo et al. 2024).

States (normalized):  N normal cells, T tumour cells, I immune cells, C drug concentration

    dN/dt = r2 N (1 - b2 N) - c4 T N - a3 (1 - e^-C) N
    dT/dt = r1 T (1 - b1 T) - c2 I T - c3 T N - a2 (1 - e^-C) T
    dI/dt = s + rho I T / (alpha + T) - c1 I T - d1 I - a1 (1 - e^-C) I
    dC/dt = -d2 C + u

Sources of every number
    parameters   Padmanabhan et al. 2017, Table 1 (from de Pillis & Radunskaya 2003);
                 identical values in DTR-Bench AhnChemoEnv
    N0, T0, I0   0.9, 0.2, 0.005: case 2 of Ahn & Park (2011), the default initial state
                 of DTR-Bench AhnChemoEnv
    toxicity     N < 0.7 N0 ends the episode, as in DTR-Bench AhnChemoEnv
    horizon      150 days, the DTR-Bench default (600 steps of 6 h)
    variability  every parameter scaled by U(1 - v, 1 + v); v = 0.1 matches the +-10% robustness
                 test of Padmanabhan et al. (2017) and the 10% PK/PD variation of DTR-Bench
Task definition (reward, cure threshold, daily decisions, dose levels 0 / 0.5 / 1) is the same
as in the main experiments, so the two models are compared on the same decision problem.
"""
import numpy as np
from gymnasium import spaces

from chemo_env import ChemoEnv

PILLIS_PARAMS = dict(a1=0.2, a2=0.3, a3=0.1, b1=1.0, b2=1.0, c1=1.0, c2=0.5, c3=1.0, c4=1.0,
                     d1=0.2, d2=1.0, r1=1.5, r2=1.0, s=0.33, alpha=0.3, rho=0.01)


class PillisEnv(ChemoEnv):
    """Same task and interface as ChemoEnv; state = [T, N, I, C] (T and N first, as in ChemoEnv).

    Observation (full state): [log10(T)/3, N, I, C, t/H]. Terminal outcomes as in ChemoEnv:
    toxicity (N < 0.7 N0), cure (T < cure_level), timeout at the horizon.
    """

    obs_layout = "pillis"

    def __init__(self, doses=(0.0, 0.5, 1.0), horizon=150, N0=0.9, T0=0.2, I0=0.005,
                 tox_fraction=0.7, patient_variability=0.0, substeps=40, **kw):
        kw.pop("model", None)
        super().__init__(doses=doses, horizon=horizon, T0=T0, N_min=tox_fraction * N0,
                         patient_variability=patient_variability, substeps=substeps,
                         params=PILLIS_PARAMS, **kw)
        assert not self.partial, "E4 uses the full state"
        self.N0, self.I0 = N0, I0
        self.obs_layout = "pillis"
        self.observation_space = spaces.Box(
            low=np.array([-1.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([0.5, 1.5, 3.0, 3.0, 1.0], dtype=np.float32))

    def _deriv(self, y, u):
        T, N, I, C = y
        p = self.p
        k = 1.0 - np.exp(-C)
        dN = p["r2"] * N * (1 - p["b2"] * N) - p["c4"] * T * N - p["a3"] * k * N
        dT = p["r1"] * T * (1 - p["b1"] * T) - p["c2"] * I * T - p["c3"] * T * N - p["a2"] * k * T
        dI = p["s"] + p["rho"] * I * T / (p["alpha"] + T) - p["c1"] * I * T - p["d1"] * I - p["a1"] * k * I
        dC = -p["d2"] * C + u
        return np.array([dT, dN, dI, dC])

    def _integrate_day(self, u):
        super()._integrate_day(u)
        self.state = np.maximum(self.state, [1e-12, 0.0, 0.0, 0.0])

    def _obs(self):
        T, N, I, C = self.state
        return np.array([np.log10(max(T, 1e-12)) / 3.0, N, I, C, self.t / self.horizon], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super(ChemoEnv, self).reset(seed=seed)
        self.p = dict(self.base_params)
        if self.var > 0:
            for k in self.p:
                self.p[k] *= self.np_random.uniform(1 - self.var, 1 + self.var)
        self.state = np.array([self.T0, self.N0, self.I0, 0.0])
        self.t, self.prev_dose = 0, 0.0
        return self._obs(), {"params": self.p}

    def step(self, action):
        u = self.doses[int(action)]
        self.prev_dose = u
        T_prev = self.state[0]
        self._integrate_day(u)
        self.t += 1
        T, N, I, C = self.state
        reward = (np.log10(T_prev) - np.log10(T)) - self.dose_cost * u
        terminated, outcome = False, None
        if N < self.N_min:
            reward -= self.fail_penalty
            terminated, outcome = True, "toxicity"
        elif T < self.cure_level:
            reward += self.cure_bonus
            terminated, outcome = True, "cure"
        elif self.t >= self.horizon:
            reward -= 3.0 * max(np.log10(T) + 3.0, 0)
            terminated, outcome = True, "timeout"
        info = {"T": T, "N": N, "C": C, "I": I, "dose": u, "outcome": outcome}
        return self._obs(), float(reward), terminated, False, info
