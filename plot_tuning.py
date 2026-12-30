"""Plot every Optuna study: validation return of each trial (trial 0 = default configuration).
Writes figures/tuning.png and results/tuning_summary.csv."""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAMES = {"TAB": "Tabular", "DDQN": "Double DQN", "DDQN-trace": "Double DQN + trace",
         "A2C-hist": "A2C + history", "A2C-trace": "A2C + trace", "A2C-drug": "A2C + true drug",
         "A2C-ident": "A2C + true params"}

studies = sorted((os.path.basename(f)[len("trials_"):-len(".csv")] for f in glob.glob("tuning/trials_*.csv")),
                 key=lambda s: (s.split("_")[1], s))
ncol = 4
nrow = -(-len(studies) // ncol)
fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.3 * nrow), squeeze=False)
summary = []
for ax, name in zip(axes.flat, studies):
    df = pd.read_csv(f"tuning/trials_{name}.csv")
    df = df[df.state == "COMPLETE"]
    ax.plot(df.number, df.value, "o", color="#7f8c8d", ms=4, label="trial")
    ax.plot(df.number, df.value.cummax(), "-", color="#2c3e50", label="best so far")
    ax.plot(0, df.value.iloc[0], "s", color="#e67e22", ms=7, label="default (trial 0)")
    agent, exp = name.split("_")
    ax.set_title(f"{NAMES.get(agent, agent)}, {exp}", fontsize=11)
    ax.tick_params(labelsize=9)
    ax.set_xticks(range(0, len(df), 2))
    ax.grid(alpha=0.3)
    summary.append(dict(study=name, trials=len(df), default=df.value.iloc[0], best=df.value.max(),
                        default_cure=df.user_attrs_cure_rate.iloc[0],
                        best_cure=df.user_attrs_cure_rate[df.value.idxmax()]))
for ax in axes.flat[len(studies):]:
    ax.axis("off")
for r in range(nrow):
    axes[r, 0].set_ylabel("validation return")
for ax in axes[-1]:
    ax.set_xlabel("trial")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.96))
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
fig.savefig("figures/tuning.png", dpi=150)
pd.DataFrame(summary).to_csv("results/tuning_summary.csv", index=False)
print(pd.DataFrame(summary))
