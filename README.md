# Adaptive Chemotherapy Dosing with Reinforcement Learning

Final project for Introduction to Reinforcement Learning (Dr. Teddy Lazebnik).
Habib Najjar, Lior Lihovchky, Ofir Asaf.

[Report (PDF)](docs/report.pdf) | [Slides (PDF)](docs/slides.pdf) | [Walkthrough notebook](presentation.ipynb) | [Interactive demo](docs/demo.html) (download and open in a browser)

An RL agent chooses a daily chemotherapy dose for a simulated patient. The goal is to clear the
tumour without pushing healthy cells below a toxicity limit. Each episode is a new patient with
random parameters. We compare nine RL algorithms with fixed dosing protocols and with a
dynamic-programming oracle that knows each patient's parameters.

## Model

`T` is tumour burden, `N` healthy cells, `C` drug concentration and `u` the daily dose:

```
dT/dt = r_T*T*(1 - T) - a_T*(1 - exp(-C))*T
dN/dt = r_N*N*(1 - N) - a_N*(1 - exp(-C))*N
dC/dt = u - gamma*C
```

This is a reduced form of the de Pillis–Radunskaya model. The parameters and their sources are
listed in Table 1 of the report. The model is qualitative and was not fitted to clinical data.

| | |
|---|---|
| Step / horizon | 1 day / 90 days |
| Actions | dose `u` in {0, 0.5, 1.0} |
| State | `[log10(T)/3, N, C, t/90]` |
| Reward | `log10(T_prev) - log10(T) - 0.05*u` |
| Terminal outcomes | toxicity `N < 0.5` (-10), cure `T < 1e-3` (+10), timeout at day 90 (`-3*(log10(T) + 3)`) |

| Exp. | Variability | Observation |
|---|---|---|
| E1 | ±20% | Full state |
| E2 | ±40% | Full state |
| E3 | ±40% | Weekly noisy tumour scan, noisy blood count, hidden drug level |
| E4 | ±10% | Full state of the published de Pillis–Radunskaya model |

Validation patients use env seeds 5000–5049 and test patients use 10000–10299.

## Results

Cure % / toxicity % on 300 test patients, averaged over 5 training seeds (10 for A2C in E2 and E3).

| Policy | E1 | E2 | E3 |
|---|---|---|---|
| DP oracle (knows the patient) | 99.7 / 0.0 | 89.7 / 0.0 | 89.7 / 0.0 |
| CE planner (infers the patient) | – | 89.7 / 0.0 | – |
| Weekly 3on/4off | 61.0 / 39.0 | 56.0 / 42.7 | 56.0 / 42.7 |
| Threshold rule | 65.3 / 0.0 | 56.7 / 1.0 | 60.7 / 1.3 |
| A2C | **98.9 / 0.1** | 83.6 / 16.4 | 66.7 / 22.6 |
| A2C + 7-day history | – | – | **79.1 / 17.1** |
| Sarsa | 98.4 / 0.5 | 81.4 / 8.5 | 63.4 / 14.0 |
| Expected Sarsa | 98.3 / 0.5 | 82.9 / 6.8 | 64.1 / 14.5 |
| Q-learning | 98.0 / 1.3 | 84.1 / 8.9 | 75.5 / 18.5 |
| Double Q-learning | 97.5 / 1.2 | 78.3 / 15.6 | 67.5 / 21.7 |
| REINFORCE | 96.3 / 2.3 | 71.0 / 14.6 | – |
| Double DQN | 93.9 / 5.6 | 83.9 / 4.4 | 64.3 / 33.6 |
| DQN | 93.7 / 6.0 | **84.2 / 4.2** | – |
| Dyna-Q (1/5 of the episodes) | 90.7 / 7.0 | 70.8 / 19.5 | 65.9 / 25.1 |

On E4 the deep agents match maximum daily dosing (about 61% cure), and DQN does so with less than
half the drug. Confidence intervals are in `results/<exp>_summary.csv`, per-seed results in
`results/<exp>_seed_table.csv` and statistical tests in `results/stats.csv`.

`presentation.ipynb` walks through the problem, the methods and the main results. Its outputs are saved in the file, so it can be read without running anything.

## Running the code

Requires Python 3.9–3.12. No GPU is needed.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
pytest                          # 36 tests
```

Regenerate the tables and figures from the included models:

```bash
for e in E1 E2 E3 E4; do python evaluate.py --exp $e; done
python analysis.py
python plot_tuning.py
python plot_e1_grouped.py
```

Rerun the whole pipeline (tuning, training and evaluation, about 4 hours). This needs bash and
overwrites the included models and results.

```bash
JOBS=6 bash run_all.sh
SMOKE=1 bash run_all.sh         # short end-to-end check in a temporary directory
```

Individual steps:

```bash
python dp_oracle.py --exp E1
python tune.py --algo A2C --exp E1 --trials 14
python tabular.py --algo DoubleQL --exp E2 --episodes 15000 --seed 0 --config tuning/best_TAB_E2.json
python train.py --exp E3 --algo A2C --name A2C-hist --steps 300000 --seed 0 --config tuning/best_A2C-hist_E3.json
python identify.py --exp E2
python make_demo.py
```

The repository includes the trained models (`models/`, each with a JSON metadata file), the tuning
studies (`tuning/`), result tables (`results/`) and figures (`figures/`). Raw training logs are not
included, so the learning curves and `results/sample_efficiency.csv` are only regenerated after
retraining.

## Files

| File | Contents |
|---|---|
| `chemo_env.py` | Gymnasium environment for E1–E3 |
| `pillis_env.py` | de Pillis–Radunskaya model for E4 |
| `experiments.py` | Experiment settings and patient splits |
| `baselines.py` | Fixed protocols and the episode runner |
| `tabular.py` | Q-learning, Sarsa, Expected Sarsa, Double Q-learning, Dyna-Q |
| `reinforce.py` | REINFORCE with a learned baseline |
| `agents.py` | Double DQN, agent-state wrappers, A2C/DQN setup, model loading |
| `dp_oracle.py` | Dynamic-programming oracle |
| `identify.py` | Certainty-equivalent planner with online identification |
| `tune.py` | Optuna hyperparameter search |
| `train.py` | Training script for the deep agents |
| `evaluate.py` | Evaluation on the test patients |
| `analysis.py` | Statistics, overestimation, sample efficiency, policy maps |
| `plot_tuning.py`, `plot_e1_grouped.py` | Additional figures |
| `runinfo.py` | Metadata saved with each model |
| `make_demo.py` | Embeds a trained agent in `docs/demo.html` |
| `run_all.sh` | Full pipeline |
| `presentation.ipynb` | Walkthrough of the project, with outputs saved |
| `tests/` | 36 automated tests, including the three structural properties |
| `docs/` | Report and slides (HTML and PDF) and the demo |
