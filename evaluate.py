"""Evaluate baselines, the DP reference and every trained agent (every seed) on the same
300 TEST patients (env seeds 10000..10299, never used for training or tuning).

Writes
  results/<exp>_per_patient.csv   one row per (method, seed, patient)
  results/<exp>_per_seed.csv      one row per (method, seed)
  results/<exp>_summary.csv       mean, std and 95% t-interval over seeds
  figures/<exp>_outcomes.png, <exp>_trajectories.png, <exp>_learning_curves.png

Usage: python evaluate.py --exp E1
"""
import argparse
import glob
import os
import re
from collections import defaultdict
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

from agents import load_model, make_env
from baselines import BASELINES, run_policy
from experiments import EXPERIMENTS, N_TEST, TEST_SEED0

TABULAR = ("QL", "SARSA", "ExpSARSA", "DoubleQL", "DynaQ")
DP_NAME = "DP oracle (known patient)"
CE_NAME = "CE planner (identifies patient)"
COLORS = {"A2C": "#1f77b4", "A2C-hist": "#6baed6", "A2C-trace": "#08306b", "REINFORCE": "#9467bd",
          "DQN": "#ff7f0e", "DQN-default": "#fdae6b", "DDQN": "#d62728", "DDQN-n3": "#8c564b",
          "DDQN-hist": "#e377c2", "DDQN-trace": "#7f7f7f", "QL": "#2ca02c", "SARSA": "#bcbd22",
          "ExpSARSA": "#17becf", "DoubleQL": "#98df8a", "DynaQ": "#006d2c",
          "A2C-tox3": "#c6dbef", "A2C-tox30": "#3182bd"}


def label_of(path):
    return re.match(r".*/(.+)_s(\d+)\.", path).groups()


def episodes(exp, policy=None, model=None, label=""):
    env = make_env(EXPERIMENTS[exp], label)
    return [run_policy(env, policy, seed=TEST_SEED0 + i, sb3_model=model) for i in range(N_TEST)]


def eval_model(args):
    exp, path = args
    torch.set_num_threads(1)
    label, seed = label_of(path)
    runs = episodes(exp, model=load_model(path), label=label)
    return label, int(seed), runs


def patient_rows(method, seed, runs):
    return [dict(method=method, seed=seed, patient=i, outcome=r["outcome"], days=r["days"],
                 drug=float(sum(r["dose"])), min_healthy=float(min(r["N"])), ret=r["return"])
            for i, r in enumerate(runs)]


def seed_metrics(df):
    cured = df[df.outcome == "cure"]
    return pd.Series(dict(
        cure=100 * (df.outcome == "cure").mean(),
        toxicity=100 * (df.outcome == "toxicity").mean(),
        days_to_cure=cured.days.mean() if len(cured) else np.nan,
        drug=df.drug.mean(), min_healthy=df.min_healthy.mean(), ret=df.ret.mean()))


def summarize(per_seed):
    out = []
    for meth, g in per_seed.groupby("method", sort=False):
        row = dict(method=meth, n_seeds=len(g))
        for k in ("cure", "toxicity", "days_to_cure", "drug", "min_healthy", "ret"):
            v = g[k].dropna().values
            row[f"{k}_mean"] = v.mean() if len(v) else np.nan
            row[f"{k}_std"] = v.std(ddof=1) if len(v) > 1 else np.nan
            half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
            row[f"{k}_ci95"] = half
        out.append(row)
    return pd.DataFrame(out).set_index("method")


def hierarchical_bootstrap(per_patient, B=4000, seed=0):
    """95% intervals for cure% and toxicity% that include BOTH sources of variation:
    resample training seeds with replacement, then patients within each resampled seed.
    Deterministic policies (baselines, DP) have one 'seed', so only patients are resampled."""
    rng = np.random.default_rng(seed)
    out = {}
    for meth, g in per_patient.groupby("method", sort=False):
        seeds = sorted(g.seed.unique())
        for key, outcome in (("cure", "cure"), ("toxicity", "toxicity")):
            M = np.stack([g[g.seed == s].sort_values("patient").outcome.eq(outcome).values for s in seeds])
            S, P = M.shape
            si = rng.integers(S, size=(B, S))
            pi = rng.integers(P, size=(B, S, P))
            vals = 100 * M[si[:, :, None], pi].mean(axis=(1, 2))
            out[(meth, key)] = np.percentile(vals, [2.5, 97.5])
    return out


# ---------------------------------------------------------------- learning curves
def read_curve(path):
    """(env steps, episode returns) from an SB3 monitor file/dir or a tabular/REINFORCE csv."""
    if os.path.isdir(path) or path.endswith(".monitor.csv"):
        files = [path] if path.endswith(".monitor.csv") else glob.glob(f"{path}/*.monitor.csv")
        df = pd.concat([pd.read_csv(f, skiprows=1) for f in files]).sort_values("t")
        return df["l"].cumsum().values, df["r"].values
    df = pd.read_csv(path)
    return df["length"].cumsum().values, df["return"].values


def curves(exp):
    grid = defaultdict(list)
    for p in sorted(glob.glob(f"logs/{exp}/*_s*")):
        m = re.match(r".*/(.+)_s\d+(\.monitor\.csv|\.csv)?$", p)
        if m:
            grid[m.group(1)].append(read_curve(p))
    return grid


def plot_curves(ax, grid, labels, ref, title):
    for label in labels:
        if label not in grid:
            continue
        runs = grid[label]
        xmax = min(s[-1] for s, _ in runs)
        xs = np.linspace(0, xmax, 200)
        ys = np.array([np.interp(xs, s, pd.Series(r).rolling(200, min_periods=1).mean().values)
                       for s, r in runs])
        ax.plot(xs, ys.mean(0), label=f"{label} (n={len(runs)})", color=COLORS.get(label))
        ax.fill_between(xs, ys.mean(0) - ys.std(0), ys.mean(0) + ys.std(0), alpha=0.15,
                        color=COLORS.get(label))
    ax.axhline(ref, ls="--", c="gray", lw=1, label="Threshold rule")
    ax.set_xlabel("environment steps (simulated treatment days)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(EXPERIMENTS), default="E1")
    ap.add_argument("--workers", type=int, default=8)
    exp = ap.parse_args().exp
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    rows, examples = [], {}
    for name, pol in BASELINES.items():
        runs = episodes(exp, policy=pol)
        rows += patient_rows(name, 0, runs)
        examples[name] = runs[0]

    ce_file = f"results/{exp}_ce_per_patient.csv"
    if os.path.exists(ce_file):  # certainty-equivalent planner (identify.py), one deterministic run
        ce = pd.read_csv(ce_file)
        rows += [dict(method=CE_NAME, seed=0, **r) for r in ce.to_dict("records")]

    dp_file = f"results/{'E2' if exp == 'E3' else exp}_dp_per_patient.csv"
    if os.path.exists(dp_file):  # the DP planner observes the full state; E3 patients = E2 patients
        dp = pd.read_csv(dp_file)
        rows += [dict(method=DP_NAME, seed=0, **r) for r in dp.to_dict("records")]

    paths = sorted(glob.glob(f"models/{exp}/*_s*.zip") + glob.glob(f"models/{exp}/*_s*.npz")
                   + glob.glob(f"models/{exp}/*_s*.pt"))
    with Pool(ap.parse_args().workers) as pool:
        for label, seed, runs in pool.imap(eval_model, [(exp, p) for p in paths]):
            rows += patient_rows(label, seed, runs)
            if seed == 0:
                examples[label] = runs[0]
            oc = [r["outcome"] for r in runs]
            print(f"{label:12s} seed {seed}: cure {100 * oc.count('cure') / N_TEST:5.1f}%  "
                  f"tox {100 * oc.count('toxicity') / N_TEST:5.1f}%", flush=True)

    per_patient = pd.DataFrame(rows)
    per_patient.to_csv(f"results/{exp}_per_patient.csv", index=False)
    per_seed = (per_patient.groupby(["method", "seed"], sort=False)
                .apply(seed_metrics, include_groups=False).reset_index())
    per_seed.to_csv(f"results/{exp}_per_seed.csv", index=False)
    agg = summarize(per_seed)
    boot = hierarchical_bootstrap(per_patient)
    for k in ("cure", "toxicity"):
        agg[f"{k}_lo"] = [boot[(m, k)][0] for m in agg.index]
        agg[f"{k}_hi"] = [boot[(m, k)][1] for m in agg.index]
    agg.to_csv(f"results/{exp}_summary.csv")
    # per-seed table of the learned agents (cure% / toxicity% on the 300 test patients, every seed)
    learned = per_seed[per_seed.method.isin([m for m in agg.index if agg.loc[m, "n_seeds"] > 1])]
    (learned.pivot(index="method", columns="seed", values="cure").round(1)
     .join(learned.pivot(index="method", columns="seed", values="toxicity").round(1), lsuffix="_cure",
           rsuffix="_tox")).to_csv(f"results/{exp}_seed_table.csv")

    print(f"\n{exp}  method                      cure% [95% CI]       tox% [95% CI]       days   drug  return")
    for meth, r in agg.iterrows():
        ci = lambda k: f"[{r[k + '_lo']:4.1f},{r[k + '_hi']:5.1f}]"
        print(f"   {meth:26s} {r.cure_mean:5.1f} {ci('cure')}  {r.toxicity_mean:5.1f} {ci('toxicity')}  "
              f"{r.days_to_cure_mean:5.1f}  {r.drug_mean:5.1f}  {r.ret_mean:6.2f}")

    # ---------- Figure: outcome bars (mean ± 95% CI over seeds) ----------
    show = [m for m in agg.index if m != "No treatment" and "tox" not in m]
    fig, ax = plt.subplots(figsize=(max(10, 0.62 * len(show)), 4.6))
    x = np.arange(len(show))
    a = agg.loc[show]
    err = lambda k: np.vstack([a[f"{k}_mean"] - a[f"{k}_lo"], a[f"{k}_hi"] - a[f"{k}_mean"]]).clip(0)
    ax.bar(x - 0.2, a.cure_mean, 0.4, yerr=err("cure"), capsize=2, label="cured %", color="#27ae60")
    ax.bar(x + 0.2, a.toxicity_mean, 0.4, yerr=err("toxicity"), capsize=2, label="toxicity %",
           color="#c0392b")
    ax.set_xticks(x, [s.replace(" (known patient)", "\n(known patient)") for s in show], rotation=35,
                  ha="right", fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of 300 test patients")
    var = int(100 * EXPERIMENTS[exp]["patient_variability"])
    ax.set_title(f"{exp}: outcomes on unseen test patients (±{var}% parameters); error bars = 95% bootstrap CI (seeds x patients)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"figures/{exp}_outcomes.png", dpi=150)

    # ---------- Figure: one test patient under several policies ----------
    cand = ["Weekly 3on/4off", "Threshold rule", "QL", "DynaQ", "DDQN", "A2C", "A2C-trace", "REINFORCE"]
    show = [s for s in cand if s in examples][:6]
    fig, axes = plt.subplots(3, len(show), figsize=(3.4 * len(show), 7.8), sharex=True, sharey="row")
    for j, name in enumerate(show):
        tr = examples[name]
        days = np.arange(len(tr["T"]))
        axes[0, j].semilogy(days, tr["T"], color="#c0392b")
        axes[0, j].axhline(1e-3, ls="--", c="gray", lw=0.8)
        axes[0, j].set_title(f"{name}\n({tr['outcome']}, day {tr['days']})", fontsize=10)
        axes[1, j].plot(days, tr["N"], color="#2471a3")
        axes[1, j].axhline(make_env(EXPERIMENTS[exp]).unwrapped.N_min, ls="--", c="gray", lw=0.8)
        axes[2, j].bar(days[1:], tr["dose"], color="#7d3c98", width=0.9)
        axes[2, j].set_xlabel("day")
    axes[0, 0].set_ylabel("tumor T (log)")
    axes[1, 0].set_ylabel("healthy cells N")
    axes[2, 0].set_ylabel("daily dose u")
    fig.suptitle(f"{exp}: the same test patient under each policy (dashed: cure level / toxicity limit)")
    fig.tight_layout()
    fig.savefig(f"figures/{exp}_trajectories.png", dpi=150)

    # ---------- Figure: learning curves ----------
    grid = curves(exp)
    if not grid:  # raw training logs are not shipped with the repository: keep the existing figure
        print("no training logs found -> learning-curve figure left unchanged")
        print("figures saved")
        return
    deep = [l for l in ["A2C", "A2C-hist", "A2C-trace", "REINFORCE", "DQN", "DQN-default", "DDQN",
                        "DDQN-n3", "DDQN-hist", "DDQN-trace"] if l in grid]
    tab = [l for l in TABULAR if l in grid]
    ref = agg.loc["Threshold rule", "ret_mean"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    plot_curves(axes[0], grid, deep, ref, f"{exp}: function approximation (mean ± std over seeds)")
    plot_curves(axes[1], grid, tab, ref, f"{exp}: tabular (mean ± std over seeds)")
    axes[0].set_ylabel("episode return (rolling mean of 200)")
    axes[0].set_ylim(bottom=max(axes[0].get_ylim()[0], -12))
    fig.tight_layout()
    fig.savefig(f"figures/{exp}_learning_curves.png", dpi=150)
    print("figures saved")


if __name__ == "__main__":
    main()
