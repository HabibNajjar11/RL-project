"""E1 outcomes grouped into fixed protocols, RL agents and the oracle (used in the slides).
Reads results/E1_summary.csv and writes figures/E1_outcomes_grouped.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {"SARSA": "Sarsa", "ExpSARSA": "Expected Sarsa", "QL": "Q-learning", "DoubleQL": "Double Q-learning",
         "A2C-default": "A2C (default)", "REINFORCE-default": "REINFORCE (default)", "DDQN": "Double DQN",
         "DynaQ": "Dyna-Q", "DP oracle (known patient)": "DP oracle\n(knows patient)"}

a = pd.read_csv("results/E1_summary.csv", index_col=0)
fixed = ["Max dose", "Constant low", "Weekly 3on/4off", "Threshold rule"]
oracle = ["DP oracle (known patient)"]
learned = a.drop(index=fixed + oracle + ["No treatment"]).sort_values("cure_mean", ascending=False).index
groups = [("Fixed protocols", fixed, "#eceff1"), ("RL agents", list(learned), "#e3f0fb"),
          ("Oracle", oracle, "#fdf2e0")]


def err(r, k):
    return np.vstack([r[f"{k}_mean"] - r[f"{k}_lo"], r[f"{k}_hi"] - r[f"{k}_mean"]]).clip(0)


fig, ax = plt.subplots(figsize=(13, 5.2))
x0, ticks, labels, gap = 0, [], [], 0.9
for gname, ms, bg in groups:
    xs = x0 + np.arange(len(ms))
    ax.axvspan(xs[0] - 0.6, xs[-1] + 0.6, color=bg, zorder=0)
    ax.text((xs[0] + xs[-1]) / 2, 108, gname, ha="center", va="bottom", fontsize=11,
            fontweight="bold", color="#1b2631")
    r = a.loc[ms]
    ax.bar(xs - 0.2, r.cure_mean, 0.4, yerr=err(r, "cure"), capsize=2, color="#27ae60", zorder=3,
           label="cured %" if x0 == 0 else None)
    ax.bar(xs + 0.2, r.toxicity_mean, 0.4, yerr=err(r, "toxicity"), capsize=2, color="#c0392b", zorder=3,
           label="toxicity %" if x0 == 0 else None)
    ticks += list(xs)
    labels += [NAMES.get(m, m) for m in ms]
    x0 = xs[-1] + 1 + gap
ax.set_xticks(ticks, labels, rotation=35, ha="right", fontsize=10)
ax.set_xlim(-0.8, x0 - gap - 0.2)
ax.set_ylim(0, 118)
ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("% of 300 test patients")
ax.grid(axis="y", alpha=0.3, zorder=1)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=10)
ax.set_title("E1: outcomes on test patients (±20%); error bars: 95% bootstrap CI", fontsize=11, pad=8, loc="left")
fig.tight_layout()
fig.savefig("figures/E1_outcomes_grouped.png", dpi=150)
