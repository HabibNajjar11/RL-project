"""Plot every Optuna study: validation return of each trial (trial 0 = hand-picked defaults),
and write results/tuning_summary.csv (default vs. best trial of every study)."""
import glob
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

order = {"E1": 0, "E2": 1, "E3": 2}
files = sorted(glob.glob("tuning/trials_*.csv"), key=lambda f: (order[f[-6:-4]], f))
ncol = 5
nrow = -(-len(files) // ncol)
fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.9 * nrow), squeeze=False)
summary = []
for ax, f in zip(axes.flat, files):
    name = re.match(r"tuning/trials_(.+)\.csv", f).group(1)
    df = pd.read_csv(f)
    df = df[df.state == "COMPLETE"]
    ax.plot(df.number, df.value, "o", color="#7f8c8d", ms=4, label="trial")
    ax.plot(df.number, df.value.cummax(), "-", color="#2c3e50", label="best so far")
    ax.plot(0, df.value.iloc[0], "s", color="#e67e22", ms=8, label="defaults (trial 0)")
    ax.set_title(f"{name.replace('_', ' · ')} ({len(df)} trials)", fontsize=10)
    ax.tick_params(labelsize=8)
    ax.set_xlabel("trial")
    ax.grid(alpha=0.3)
    cure = "user_attrs_cure_rate"
    summary.append(dict(study=name, trials=len(df), default=df.value.iloc[0], best=df.value.max(),
                        default_cure=df[cure].iloc[0] if cure in df else None,
                        best_cure=df.loc[df.value.idxmax(), cure] if cure in df else None))
for ax in axes.flat[len(files):]:
    ax.axis("off")
for r in range(nrow):
    axes[r, 0].set_ylabel("validation return\n(mean of 2 seeds)")
axes[0, 0].legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/tuning.png", dpi=150)
pd.DataFrame(summary).to_csv("results/tuning_summary.csv", index=False)
print(pd.DataFrame(summary))
