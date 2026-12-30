# Adaptive Chemotherapy Dosing with Reinforcement Learning

Final project, Introduction to Reinforcement Learning (Dr. Teddy Lazebnik).
Habib Najjar · Lior Lihovchky · Ofir Asaf.

**📄 [Report (PDF)](docs/report.pdf) · 📊 [Slides (PDF)](docs/slides.pdf) · 🎮 [Interactive demo](docs/demo.html)** (download and open in a browser)

Hebrew versions of the write-up and the talk: [`hebrewdocs/`](hebrewdocs/).

An RL agent chooses a daily chemotherapy dose for a simulated patient. It must eradicate the tumour
without letting healthy cells drop below a toxicity limit. Every episode is a new patient with random
parameters, so a fixed schedule that suits one patient poisons another. Using only methods taught in
the course, we compare tabular TD control, Dyna-Q, DQN / Double DQN and policy-gradient methods with
fixed protocols and with a dynamic-programming oracle that knows each patient — on 300 held-out test
patients, 5 training seeds per agent, every method tuned separately per experiment — and cross-check
the conclusions on the published de Pillis–Radunskaya benchmark model.

## Methods (all from the course)

| Lecture | Method | File |
|---|---|---|
| L3 MDPs & DP | finite-horizon value iteration on each patient's known model (oracle) | `dp_oracle.py` |
| L6 Model-free control | Q-learning, Sarsa, Expected Sarsa, Double Q-learning | `tabular.py` |
| L8 Planning & models | Dyna-Q with a learned sample model | `tabular.py` |
| L10 Deep RL | DQN (replay + target network), Double DQN | `agents.py` (SB3) |
| L9 Policy gradients | REINFORCE with value baseline; A2C (advantage actor-critic) | `reinforce.py`, `agents.py` |
| L1 Agent state | S = O · last 7 observations · designed update with a dose trace | `agents.py` |
| L3 + L8 combined | certainty-equivalent planner: identifies the patient online, re-solves the DP | `identify.py` |

## Model and where its numbers come from

`T` tumour, `N` healthy cells, `C` drug concentration, `u` daily dose (normalized):

```
dT/dt = r_T·T·(1 − T) − a_T·(1 − e^(−C))·T
dN/dt = r_N·N·(1 − N) − a_N·(1 − e^(−C))·N
dC/dt = u − γ·C
```

A reduced form of the de Pillis & Radunskaya chemotherapy model. Every number is documented in the
report (Table 1) with its meaning and either a published source or a stated design reason, e.g.
`r_T = 0.10/day` ⇒ 7-day doubling, typical of fast-growing tumours (Friberg & Mattson 1997);
toxicity limit `N < 0.5` ⇒ neutropenia, the primary dose-limiting toxicity (Crawford et al. 2004;
CTCAE v5.0); log-reduction reward ⇒ the log-kill principle (Skipper et al. 1964).
The model is qualitative and not fitted to clinical data.

| | |
|---|---|
| Step / horizon | 1 day / 90 days |
| Actions | dose `u ∈ {0, 0.5, 1.0}` |
| State (full observation) | `[log10(T)/3, N, C, t/90]` |
| Reward | `log10(T_prev) − log10(T) − 0.05·u` |
| Terminal outcomes | toxicity `N < 0.5` (−10) · cure `T < 1e-3` (+10) · timeout at day 90 (−3·(log10 T + 3)) — all `terminated`, never truncated |

| Exp. | Patients | Observation |
|---|---|---|
| E1 | ±20% | full state |
| E2 | ±40% | full state |
| E3 | ±40% | weekly noisy tumour scan, noisy blood count, drug hidden |
| E4 | ±10% | published de Pillis–Radunskaya model (Padmanabhan et al. 2017 parameters, DTR-Bench setup) |

Patient splits (env seeds): training random · validation 5000–5049 (tuning only) · test 10000–10299.

## Results (300 test patients, mean over 5 seeds; cure % / toxicity %)

| | E1 (±20%) | E2 (±40%) | E3 (partial obs.) |
|---|---|---|---|
| DP oracle (knows the patient) | 99.7 / 0.0 | 89.7 / 0.0 | 89.7 / 0.0 |
| Weekly 3on/4off | 61.0 / 39.0 | 56.0 / 42.7 | 56.0 / 42.7 |
| Threshold rule | 65.3 / 0.0 | 56.7 / 1.0 | 60.7 / 1.3 |
| A2C (tuned) | **98.9 / 0.1** | 83.6 / 16.4 | 66.7 / 22.6 |
| A2C, 7-day history state | – | – | **79.1 / 17.1** |
| **CE planner** (infers the patient) | – | **89.7 / 0.0** | – |
| Sarsa | 98.4 / 0.5 | 81.4 / 8.5 | 63.4 / 14.0 |
| Expected Sarsa | 98.3 / 0.5 | 82.9 / 6.8 | 64.1 / 14.5 |
| Q-learning | 98.0 / 1.3 | 84.1 / 8.9 | 75.5 / 18.5 |
| Double Q-learning | 97.5 / 1.2 | 78.3 / 15.6 | 67.5 / 21.7 |
| REINFORCE | 96.3 / 2.3 | 71.0 / 14.6 | – |
| Double DQN | 93.9 / 5.6 | 83.9 / 4.4 | 64.3 / 33.6 |
| DQN | 93.7 / 6.0 | **84.2 / 4.2** | – |
| Dyna-Q (1/5 of the episodes) | 90.7 / 7.0 | 70.8 / 19.5 | 65.9 / 25.1 |

95% intervals (bootstrap over seeds and patients): `results/<exp>_summary.csv`; per-seed:
`results/<exp>_seed_table.csv`; statistics: `results/stats.csv`.

### Structural results (Section 3.5 of the report, verified in `tests/test_theory.py`)

1. **Triangular dynamics** — the drug is driven by the dose alone; tumour and healthy cells are
   independent scalar ODEs driven by the drug. They interact only through it.
2. **The dose trace *is* the drug level** — `C_t = ((1−e^−γ)/γ)·z_t` with `z_t = e^−γ·z_{t−1} + u_{t−1}`,
   exactly (error < 1e-6). The hidden drug level is recoverable from the agent's own past doses.
3. **Monotone value** — the optimal value never decreases in healthy cells, and `V − log10(T)` never
   increases in tumour burden; checked at every adjacent pair across 18 time slices of the planner's
   61x41x23 value grid - 2,028,600 comparisons, zero violations.

These predict the headline ablation: handing an agent the *true* drug level is provably redundant, and
it costs 11 cure points in E3. Handing it the true patient parameters helps (+3.4 points on E2) but
leaves it below the oracle — whereas the **certainty-equivalent planner**, which infers those same four
parameters online (two 2-parameter fits, by result 1), reproduces the oracle on **all 300** E2 patients.

Other findings: the most-overestimating seed of Q-learning, DQN and Double DQN is each algorithm's
worst seed; Dyna-Q needs 3.8× fewer samples than Q-learning; a 3 / 10 / 30 toxicity penalty gives the
same toxicity; the dose-trace agent state hurts Double DQN even when tuned for it. On the published
model (E4) every agent ties with "maximum dose every day" (≈ 61% cure) — that model has little
cure–toxicity trade-off — but DQN does so with less than half the drug.

## Reproduce — three levels

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

pytest                                   # 1) 36 tests, a few seconds
for e in E1 E2 E3 E4; do python evaluate.py --exp $e; done   # 2) all tables from the included
python analysis.py; python plot_tuning.py                    #    trained models (minutes)
JOBS=6 bash run_all.sh                   # 3) full re-run: tuning + training + evaluation (~4 h, no GPU)
SMOKE=1 bash run_all.sh                  #    2-minute end-to-end smoke test
```

The repository includes every trained model (`models/`, each with a JSON file recording command,
configuration, seed, package versions and git commit), the tuning studies (`tuning/`), all result tables
(`results/`) and figures (`figures/`). Raw training logs (117 MB) are not included; the learning-curve
figures and `results/sample_efficiency.csv` are.

Single steps, for example:

```bash
python dp_oracle.py --exp E1
python tune.py --algo A2C --exp E1 --trials 14
python tabular.py --algo DoubleQL --exp E2 --episodes 15000 --seed 0 --config tuning/best_TAB_E2.json
python train.py --exp E3 --algo A2C --name A2C-hist --steps 300000 --seed 0 --config tuning/best_A2C-hist_E3.json
python identify.py --exp E2              # the certainty-equivalent planner on 300 patients
python make_demo.py                      # rebuilds docs/demo.html from a trained agent
```

## Files

| File | Contents |
|---|---|
| `chemo_env.py` | main Gymnasium environment (full and partial observation) and environment factory |
| `pillis_env.py` | published de Pillis–Radunskaya benchmark model (E4), parameters with sources |
| `experiments.py` | settings of E1–E4 and the patient splits |
| `baselines.py` | fixed protocols and the episode runner |
| `tabular.py` | Q-learning, Sarsa, Expected Sarsa, Double Q-learning, Dyna-Q |
| `reinforce.py` | REINFORCE with a learned baseline |
| `agents.py` | Double DQN, agent-state wrappers, A2C/DQN factories, model loading |
| `dp_oracle.py` | value-iteration oracle with the known patient model |
| `identify.py` | certainty-equivalent planner: online identification + DP replanning |
| `tune.py`, `plot_tuning.py` | per-experiment Optuna search and its figure |
| `train.py` | training of A2C / REINFORCE / DQN / DDQN |
| `evaluate.py` | test evaluation, bootstrap intervals → `results/`, `figures/` |
| `analysis.py` | statistics, overestimation, sample efficiency, policy maps, ablation, summary |
| `runinfo.py` | run metadata written next to every model |
| `make_demo.py`, `docs/demo_template.html` | interactive browser demo |
| `tests/` | 36 automated tests, including the three structural results |
| `run_all.sh` | full pipeline |
| `docs/` | report and slides (HTML source and PDF), demo |
| `hebrewdocs/` | Hebrew guide and slides (PDF + HTML source) |
