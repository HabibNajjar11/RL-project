"""Analyses that go beyond the per-experiment tables (run after evaluate.py for E1-E3).

  1. Statistics (exploratory): for the best agent of each experiment vs. every other learned
     agent, the cure-rate difference with a paired hierarchical-bootstrap 95% CI (seeds and
     patients resampled; the same patients for both methods) and a Welch t-test over the 5
     seed means (Holm-corrected); per-patient McNemar test vs. the DP oracle.
                                                    -> results/stats.csv
  2. Overestimation bias (Lectures 6/10): on E1 test episodes, the agent's own estimate
     max_a Q(S_t, a) minus the discounted return G_t it actually obtained afterwards.
     DQN vs. Double DQN, and Q-learning vs. Double Q-learning.
                                                    -> results/overestimation.csv, figures/overestimation.png
  3. Sample efficiency: environment steps until the rolling return first exceeds the
     threshold rule's return.                       -> results/sample_efficiency.csv
  4. Policy maps (E1): greedy dose over (tumor, healthy cells) at day 30 for the DP oracle on
     the nominal patient and for the learned agents; dose usage on test patients.
                                                    -> figures/E1_policy_map.png, results/E1_dose_usage.csv
  5. Reward ablation (E2): toxicity penalty 3 / 10 / 30 for A2C.  -> figures/reward_ablation.png
  6. Cross-experiment summary figure.               -> figures/summary.png

Usage: python analysis.py
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import ListedColormap
from scipy import stats

import dp_oracle as dp
from agents import load_model, make_env
from baselines import run_policy
from chemo_env import ChemoEnv
from evaluate import CE_NAME, COLORS, DP_NAME, curves
from experiments import EXPERIMENTS, TEST_SEED0

torch.set_num_threads(1)
BASE = {"No treatment", "Max dose", "Constant low", "Weekly 3on/4off", "Threshold rule", DP_NAME, CE_NAME}
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def learned(df):
    return [m for m in df.method.unique() if m not in BASE and "tox" not in m]


# ---------------------------------------------------------------- 1. statistics
def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def mcnemar(a, b):
    """Exact McNemar test on paired binary outcomes (cured or not)."""
    n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))
    return n01, n10, stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0


def boot_diff(pp, a, b, B=4000, seed=0):
    """Paired hierarchical bootstrap of cure%(a) - cure%(b): resample seeds of each method
    independently, and ONE common set of patients (patients are paired across methods)."""
    rng = np.random.default_rng(seed)
    mats = []
    for m in (a, b):
        g = pp[pp.method == m]
        mats.append(np.stack([g[g.seed == s].sort_values("patient").outcome.eq("cure").values
                              for s in sorted(g.seed.unique())]))
    P = mats[0].shape[1]
    pi = rng.integers(P, size=(B, P))
    est = []
    for M in mats:
        si = rng.integers(M.shape[0], size=(B, M.shape[0]))
        est.append(100 * M[si[:, :, None], pi[:, None, :]].mean(axis=(1, 2)))
    d = est[0] - est[1]
    return np.percentile(d, [2.5, 97.5])


rows = []
for exp in ("E1", "E2", "E3"):
    ps = pd.read_csv(f"results/{exp}_per_seed.csv")
    pp = pd.read_csv(f"results/{exp}_per_patient.csv")
    agents = learned(ps)
    best = max(agents, key=lambda m: ps[ps.method == m].cure.mean())
    others = [m for m in agents if m != best]
    pv = [stats.ttest_ind(ps[ps.method == best].cure, ps[ps.method == m].cure, equal_var=False).pvalue
          for m in others]
    for m, p, pa in zip(others, pv, holm(np.array(pv))):
        lo, hi = boot_diff(pp, best, m)
        rows.append(dict(exp=exp, test="best vs other: cure diff (paired bootstrap CI) + Welch t over seeds",
                         a=best, b=m,
                         diff=ps[ps.method == best].cure.mean() - ps[ps.method == m].cure.mean(),
                         ci_lo=lo, ci_hi=hi, p=p, p_holm=pa))
    dpc = pp[pp.method == DP_NAME].sort_values("patient").outcome.eq("cure").values
    for m in agents:  # majority vote over seeds: is the patient cured by this method?
        cured = (pp[pp.method == m].assign(c=lambda d: d.outcome == "cure")
                 .groupby("patient").c.mean().sort_index().values >= 0.5)
        n01, n10, p = mcnemar(dpc, cured)
        rows.append(dict(exp=exp, test="McNemar vs DP (majority over seeds)", a=DP_NAME, b=m,
                         diff=100 * (dpc.mean() - cured.mean()), p=p, p_holm=np.nan,
                         only_agent_cures=n01, only_dp_cures=n10))
pd.DataFrame(rows).to_csv("results/stats.csv", index=False)
print("stats -> results/stats.csv")


# ---------------------------------------------------------------- 2. overestimation
def q_all(model, obs):
    if hasattr(model, "q_values"):  # tabular
        return np.asarray(model.q_values(obs))
    with torch.no_grad():
        t = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None])
        return model.q_net(t).numpy()[0]


def overestimation(path, n=100, gamma=0.99):
    model = load_model(path)
    if hasattr(model, "gamma"):
        gamma = model.gamma
    env = make_env(EXPERIMENTS["E1"])
    bias0, bias_all = [], []
    for i in range(n):
        obs, _ = env.reset(seed=TEST_SEED0 + i)
        qs, rs, done = [], [], False
        while not done:
            q = q_all(model, obs)
            qs.append(q.max())
            obs, r, term, trunc, _ = env.step(int(np.argmax(q)))
            rs.append(r)
            done = term or trunc
        G, g = np.zeros(len(rs)), 0.0
        for t in reversed(range(len(rs))):
            g = rs[t] + gamma * g
            G[t] = g
        bias0.append(qs[0] - G[0])
        bias_all.extend(np.array(qs) - G)
    return np.mean(bias0), np.mean(bias_all)


ov = []
for label in ("DQN", "DDQN", "DDQN-n3", "QL", "DoubleQL"):
    for p in sorted(glob.glob(f"models/E1/{label}_s*.zip") + glob.glob(f"models/E1/{label}_s*.npz")):
        b0, ba = overestimation(p)
        ov.append(dict(method=label, seed=int(re.search(r"_s(\d+)", p).group(1)), bias_start=b0, bias_all=ba))
ov = pd.DataFrame(ov)
ov.to_csv("results/overestimation.csv", index=False)
if len(ov):
    g = ov.groupby("method", sort=False).bias_all.agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(g.index, g["mean"], yerr=g["std"].fillna(0), capsize=4, color=[COLORS.get(m) for m in g.index])
    for m in g.index:
        ax.scatter([m] * (ov.method == m).sum(), ov[ov.method == m].bias_all, color="k", s=10, zorder=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("mean of  max_a Q(S_t,a) − G_t")
    ax.set_title("E1: value estimate minus realized return (100 test patients)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/overestimation.png", dpi=150)
    print(g)

# ---------------------------------------------------------------- 3. sample efficiency
se = []
for exp in ("E1", "E2"):
    ref = pd.read_csv(f"results/{exp}_summary.csv", index_col=0).loc["Threshold rule", "ret_mean"]
    for label, runs in curves(exp).items():
        if "tox" in label:  # trained with a different reward scale: returns not comparable
            continue
        for s, r in runs:
            sm = pd.Series(r).rolling(200, min_periods=200).mean().values
            hit = np.where(sm > ref)[0]
            se.append(dict(exp=exp, method=label, steps_to_threshold=s[hit[0]] if len(hit) else np.nan,
                           total_steps=s[-1]))
se = pd.DataFrame(se)
if len(se):
    se.to_csv("results/sample_efficiency.csv", index=False)
    print(se.groupby(["exp", "method"]).steps_to_threshold.agg(["median", "count"]))
else:  # raw training logs are not shipped with the repository: keep the existing results
    print("no training logs found -> results/sample_efficiency.csv left unchanged")

# ---------------------------------------------------------------- 4. policy maps (E1)
logT = np.linspace(-3, np.log10(0.5), 70)
Ns = np.linspace(0.5, 1.0, 50)
drugs = [0.0, 0.5, 1.0]
DAY = 30
env = ChemoEnv(**EXPERIMENTS["E1"])
env.reset(seed=0)
env.p = dict(env.base_params)  # the nominal (average) patient
V = dp.solve(env, env.p)


def dp_dose(lt, n, c):
    T = np.array(10.0 ** lt)
    best, bq = 0, -np.inf
    for a, u in enumerate(env.doses):
        T2, N2, C2 = dp.rk4_day(T, np.array(n), np.array(c), u, env.p)
        r, cont, x2 = dp.step_outcome(env, lt, T2, N2, C2, u, False)
        v2 = dp.map_coordinates(V[DAY + 1], dp.to_index(x2, N2, C2).reshape(3, 1), order=1, mode="nearest")[0]
        q = float(r + 0.99 * cont * v2)
        if q > bq:
            best, bq = a, q
    return best


agents = {"DP oracle\n(nominal patient)": None}
for label, ext in (("A2C", "zip"), ("DDQN", "zip"), ("QL", "npz"), ("DynaQ", "npz")):
    if os.path.exists(f"models/E1/{label}_s0.{ext}"):
        agents[label] = load_model(f"models/E1/{label}_s0.{ext}")
cmap = ListedColormap(["#f2f2f2", "#9ecae1", "#08519c"])
fig, axes = plt.subplots(len(agents), len(drugs), figsize=(10.5, 2.5 * len(agents)), sharex=True, sharey=True)
for i, (name, ag) in enumerate(agents.items()):
    for j, C in enumerate(drugs):
        A = np.zeros((len(Ns), len(logT)))
        for a_, n in enumerate(Ns):
            for b, lt in enumerate(logT):
                if ag is None:
                    A[a_, b] = dp_dose(lt, n, C)
                else:
                    A[a_, b] = ag.predict(np.array([lt / 3, n, C, DAY / 90], dtype=np.float32))[0]
        ax = axes[i, j]
        ax.imshow(A, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=2,
                  extent=[logT[0], logT[-1], Ns[0], Ns[-1]])
        if i == 0:
            ax.set_title(f"drug level C = {C}")
        if j == 0:
            ax.set_ylabel(f"{name}\nhealthy cells N", fontsize=9)
        if i == len(agents) - 1:
            ax.set_xlabel("tumor log10(T)")
handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(k)) for k in range(3)]
fig.legend(handles, ["dose 0 (tabular: also unvisited cells)", "dose 0.5", "dose 1.0"],
           loc="lower center", ncol=3, frameon=False)
fig.suptitle(f"Greedy dose at day {DAY}: DP on the nominal patient vs. learned E1 agents (seed 0)", y=0.995)
fig.tight_layout(rect=(0, 0.035, 1, 0.98))
fig.savefig("figures/E1_policy_map.png", dpi=150)

use = []
pp = pd.read_csv("results/E1_per_patient.csv")
env1 = make_env(EXPERIMENTS["E1"])
for name, ag in agents.items():
    if ag is None:
        continue
    d = np.concatenate([run_policy(env1, None, seed=TEST_SEED0 + k, sb3_model=ag)["dose"] for k in range(300)])
    use.append(dict(method=name, none=np.mean(d == 0), low=np.mean(d == 0.5), high=np.mean(d == 1.0)))
pd.DataFrame(use).to_csv("results/E1_dose_usage.csv", index=False)
print(pd.DataFrame(use))

# ---------------------------------------------------------------- 5. reward ablation (E2)
s2 = pd.read_csv("results/E2_summary.csv", index_col=0)
abl = [(p, m) for p, m in ((3, "A2C-tox3"), (10, "A2C"), (30, "A2C-tox30")) if m in s2.index]
if abl:
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    xs = np.arange(len(abl))
    ax.bar(xs - 0.2, [s2.loc[m, "cure_mean"] for _, m in abl], 0.4,
           yerr=np.array([[s2.loc[m, "cure_mean"] - s2.loc[m, "cure_lo"], s2.loc[m, "cure_hi"] - s2.loc[m, "cure_mean"]]
                          for _, m in abl]).T, capsize=3, color="#27ae60", label="cured %")
    ax.bar(xs + 0.2, [s2.loc[m, "toxicity_mean"] for _, m in abl], 0.4,
           yerr=np.array([[s2.loc[m, "toxicity_mean"] - s2.loc[m, "toxicity_lo"],
                           s2.loc[m, "toxicity_hi"] - s2.loc[m, "toxicity_mean"]] for _, m in abl]).T,
           capsize=3, color="#c0392b", label="toxicity %")
    ax.set_xticks(xs, [f"penalty {p}" for p, _ in abl])
    ax.set_title("E2, A2C: toxicity penalty in the reward")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/reward_ablation.png", dpi=150)

# ---------------------------------------------------------------- 6. summary across experiments
S = {e: pd.read_csv(f"results/{e}_summary.csv", index_col=0) for e in ("E1", "E2", "E3")}
methods = ["Weekly 3on/4off", "Threshold rule", "REINFORCE", "A2C", "DQN", "DDQN", "QL", "ExpSARSA",
           "DoubleQL", "DynaQ"]
fig, ax = plt.subplots(figsize=(11, 4.2))
w = 0.84 / len(methods)
for k, m in enumerate(methods):
    vals = np.array([S[e].loc[m, "cure_mean"] if m in S[e].index else np.nan for e in S])
    lo = np.array([S[e].loc[m, "cure_lo"] if m in S[e].index else np.nan for e in S])
    hi = np.array([S[e].loc[m, "cure_hi"] if m in S[e].index else np.nan for e in S])
    err = np.nan_to_num(np.vstack([vals - lo, hi - vals])).clip(0)
    ax.bar(np.arange(3) + (k - len(methods) / 2 + 0.5) * w, vals, w, yerr=err, capsize=1.5,
           label=m, color=COLORS.get(m, "#bbbbbb" if k == 0 else "#888888"))
for i, e in enumerate(S):
    if DP_NAME in S[e].index:
        ax.hlines(S[e].loc[DP_NAME, "cure_mean"], i - 0.45, i + 0.45, colors="k", linestyles="--", lw=1.2,
                  label="DP oracle (known patient)" if i == 0 else None)
ax.set_xticks(range(3), ["E1: ±20%, full state", "E2: ±40%, full state", "E3: ±40%, partial obs."])
ax.set_ylabel("cure % (300 test patients)")
ax.set_ylim(0, 105)
ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("figures/summary.png", dpi=150)
print("analysis done")
