# Adaptive Chemotherapy Dosing with Reinforcement Learning

Final project, Introduction to Reinforcement Learning (Dr. Teddy Lazebnik) — Habib Najjar.

**📄 [Full report (PDF)](docs/report.pdf) · 📊 [Presentation slides (PDF)](docs/slides.pdf)**

An RL agent chooses a daily chemotherapy dose for a simulated patient. It must eradicate the
tumour without letting healthy cells drop below a toxicity limit. Every episode is a new patient
with random parameters, so a fixed schedule that suits one patient poisons another. Using only
methods taught in the course, we compare tabular TD control, Dyna-Q, DQN / Double DQN and
policy-gradient methods against fixed protocols and against a dynamic-programming planner that
knows each patient, on 300 held-out test patients, in three settings of increasing difficulty.

## Methods (all from the course)

| Lecture | Method | File |
|---|---|---|
| L3 MDPs & DP | finite-horizon value iteration on each patient's known model (upper reference) | `dp_oracle.py` |
| L6 Model-free control | Q-learning, Sarsa, Expected Sarsa, Double Q-learning | `tabular.py` |
| L8 Planning & models | Dyna-Q with a learned sample model | `tabular.py` |
| L10 Deep RL | DQN (replay + target network), Double DQN | `agents.py` (SB3) |
| L9 Policy gradients | REINFORCE with value baseline; A2C (advantage actor-critic) | `reinforce.py`, `agents.py` |
| L1 Agent state | S = O · last 7 observations · designed update with a dose trace | `agents.py` |

## Model

`T` tumour, `N` healthy cells, `C` drug concentration, `u` daily dose (all normalized):

```
dT/dt = r_T·T·(1 − T) − a_T·(1 − e^(−C))·T
dN/dt = r_N·N·(1 − N) − a_N·(1 − e^(−C))·N
dC/dt = u − γ·C
```

Base parameters `r_T=0.10, r_N=0.30, a_T=0.50, a_N=0.25, γ=0.50`; per patient `r_T, r_N, a_T, a_N`
are each scaled by `U(1−v, 1+v)`. RK4 with 20 sub-steps per day.

## MDP

| | |
|---|---|
| Step / horizon | 1 day / 90 days |
| Actions | dose `u ∈ {0, 0.5, 1.0}` |
| State (full observation) | `[log10(T)/3, N, C, t/90]` |
| Reward | `log10(T_prev) − log10(T) − 0.05·u` |
| Cure | `T < 1e-3` → `+10`, episode ends |
| Toxicity | `N < 0.5` → `−10`, episode ends |
| Timeout | day 90 → `−3·(log10(T)+3)` |

| Exp. | Variability `v` | Observation |
|---|---|---|
| E1 | 0.2 | full state |
| E2 | 0.4 | full state |
| E3 | 0.4 | weekly tumour scan (noise σ=0.1 on log10 T), daily blood count (σ=0.02), drug hidden |

Patient splits (env seeds): training random · validation 5000–5049 (tuning only) · test 10000–10299 (every reported number).

## Results (300 test patients, mean over 3 seeds; cure % / toxicity %)

| | E1 (±20%) | E2 (±40%) | E3 (partial obs.) |
|---|---|---|---|
| DP planner (knows the patient) | 99.7 / 0.0 | 89.7 / 0.0 | 89.7 / 0.0 |
| Weekly 3on/4off | 61.0 / 39.0 | 56.0 / 42.7 | 56.0 / 42.7 |
| Threshold rule | 65.3 / 0.0 | 56.7 / 1.0 | 60.7 / 1.3 |
| Q-learning | 92.7 / 7.2 | 79.9 / 14.4 | **74.7 / 19.6** |
| Sarsa | 97.6 / 1.4 | – | – |
| Expected Sarsa | **97.8 / 1.0** | – | – |
| Double Q-learning | 97.7 / 1.8 | **82.8 / 10.8** | 69.3 / 23.6 |
| Dyna-Q (1/5 of the episodes) | 95.4 / 4.2 | 76.9 / 13.8 | – |
| DQN | 94.1 / 5.2 | 66.6 / 33.0 | – |
| Double DQN | 96.1 / 2.8 | 69.6 / 29.2 | 71.4 / 27.7 |
| REINFORCE | 93.0 / 4.6 | 62.4 / 12.6 | – |
| A2C | 88.3 / 11.7 | 70.1 / 28.6 | 57.8 / 37.8 |
| A2C, dose-trace agent state | – | – | 68.9 / 27.1 |

Other findings: Q-learning overestimates its values (+1.30) and Double Q-learning removes the bias
(−1.14); Double DQN cuts DQN's bias from +1.02 to +0.70. Dyna-Q beats the threshold rule after about
4× fewer samples than Q-learning. Changing the toxicity penalty from 3 to 30 does not change
toxicity. Full tables: `results/`; figures: `figures/`; statistics: `results/stats.csv`.

## Reproduce

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
JOBS=4 bash run_all.sh        # about 1 hour on a 4-core laptop, no GPU
```

Single steps:

```bash
python dp_oracle.py --exp E1                                   # DP planner on the 300 test patients
python tabular.py --algo DoubleQL --exp E2 --episodes 15000 --seed 0
python tune.py --algo A2C --trials 10 --steps 100000           # tuning on E1 validation patients
python train.py --exp E1 --algo DDQN --steps 200000 --seed 0 --config tuning/best_DQN.json
python train.py --exp E3 --algo A2C --name A2C-trace --steps 300000 --seed 0 --config tuning/best_A2C.json
python evaluate.py --exp E1                                    # tables + figures for one experiment
python analysis.py                                             # statistics, bias, policy maps, summary
```

## Files

| File | Contents |
|---|---|
| `chemo_env.py` | Gymnasium environment (full and partial observation) |
| `experiments.py` | settings of E1–E3 and the patient splits |
| `baselines.py` | hand-crafted protocols and the episode runner |
| `tabular.py` | Q-learning, Sarsa, Expected Sarsa, Double Q-learning, Dyna-Q |
| `reinforce.py` | REINFORCE with a learned baseline |
| `agents.py` | Double DQN, agent-state wrappers, A2C/DQN factories, model loading |
| `dp_oracle.py` | value-iteration planner with the known patient model |
| `tune.py`, `plot_tuning.py` | Optuna search and its figure |
| `train.py` | training of A2C / REINFORCE / DQN / DDQN |
| `evaluate.py` | test-set evaluation → `results/<exp>_*.csv`, `figures/<exp>_*.png` |
| `analysis.py` | significance tests, overestimation, sample efficiency, policy maps, ablation, summary |
| `run_all.sh` | full pipeline |
| `docs/` | report and slides (HTML source and PDF) |
