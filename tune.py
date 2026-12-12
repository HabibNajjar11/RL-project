"""Hyperparameter search with Optuna (TPE sampler), separately for every experiment.

Each trial trains the agent with `--seeds` independent seeds at the FULL training budget and
scores it by the mean return on the 50 VALIDATION patients (env seeds 5000+), averaged over
the seeds. Validation patients are disjoint from the TEST patients (10000+) used in evaluate.py,
so reported test results are never tuned on. Averaging over seeds reduces the "lucky seed"
selection effect; using the full budget avoids selecting configurations that only learn fast.
Trial 0 is always the hand-picked default configuration, so tuned vs. default is a fair comparison.

Algorithms:  A2C, REINFORCE, DQN (Double DQN reuses the DQN result unless tuned itself),
             DDQN, and TAB (shared settings of the tabular family, tuned with Q-learning).

Several worker processes may share one study (sqlite storage):
    python tune.py --algo DQN --exp E1 --trials 16 --worker 0 &
    python tune.py --algo DQN --exp E1 --trials 16 --worker 1 &
Writes tuning/best_<label>_<exp>.json and tuning/trials_<label>_<exp>.csv.
"""
import argparse
import json
import os
import time

import numpy as np
import optuna
import torch
from optuna.study import MaxTrialsCallback
from optuna.trial import TrialState

from agents import DEFAULTS, algo_of, make_env, make_model
from baselines import run_policy
from experiments import EXPERIMENTS, N_VAL, VAL_SEED0
import tabular

torch.set_num_threads(1)
STEPS = {"E1": 200_000, "E2": 300_000, "E3": 300_000}     # = final training budgets
TAB_EPISODES = 15_000

p = argparse.ArgumentParser()
p.add_argument("--algo", choices=["A2C", "REINFORCE", "DQN", "DDQN", "TAB"], required=True)
p.add_argument("--exp", choices=list(EXPERIMENTS), default="E1")
p.add_argument("--name", default=None, help="run label (selects the agent state, e.g. A2C-trace)")
p.add_argument("--trials", type=int, default=16, help="total trials in the study (all workers)")
p.add_argument("--seeds", type=int, default=2, help="training seeds per trial")
p.add_argument("--steps", type=int, default=None, help="default: the final training budget")
p.add_argument("--worker", type=int, default=0)
args = p.parse_args()
label = args.name or args.algo
if args.algo != "TAB":
    assert algo_of(label) == args.algo
study_name = f"{label}_{args.exp}"
steps = args.steps or STEPS[args.exp]


def sample(trial):
    if args.algo == "TAB":
        return dict(alpha=trial.suggest_categorical("alpha", [0.05, 0.1, 0.2, 0.3]),
                    eps_end=trial.suggest_categorical("eps_end", [0.01, 0.05, 0.1]),
                    explore_frac=trial.suggest_categorical("explore_frac", [0.5, 0.8]),
                    grid=trial.suggest_categorical("grid", ["coarse", "base", "fine"]))
    common = dict(
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
        gamma=trial.suggest_categorical("gamma", [0.95, 0.98, 0.99, 0.995]),
        net=trial.suggest_categorical("net", ["small", "medium"]),
    )
    if args.algo == "A2C":
        return dict(common,
                    n_steps=trial.suggest_categorical("n_steps", [5, 8, 16, 32]),
                    ent_coef=trial.suggest_float("ent_coef", 1e-4, 5e-2, log=True),
                    gae_lambda=trial.suggest_categorical("gae_lambda", [0.9, 0.95, 1.0]))
    if args.algo == "REINFORCE":
        return dict(common, batch_episodes=trial.suggest_categorical("batch_episodes", [4, 8, 16, 32]))
    return dict(common,
                batch_size=trial.suggest_categorical("batch_size", [64, 128, 256]),
                exploration_fraction=trial.suggest_float("exploration_fraction", 0.1, 0.5),
                exploration_final_eps=trial.suggest_categorical("exploration_final_eps", [0.01, 0.02, 0.05]),
                target_update_interval=trial.suggest_categorical("target_update_interval", [500, 1000, 5000]),
                train_freq=trial.suggest_categorical("train_freq", [2, 4, 8]))


def train_one(cfg, seed):
    if args.algo == "TAB":
        return tabular.train("QL", TAB_EPISODES, seed=10_000 * (seed + 1), exp=args.exp, **cfg)
    model = make_model(args.algo, cfg, seed=10_000 * (seed + 1), env_kwargs=EXPERIMENTS[args.exp],
                       label=label)
    return model.learn(total_timesteps=steps)


def objective(trial):
    cfg = sample(trial)
    env = make_env(EXPERIMENTS[args.exp], label if args.algo != "TAB" else "")
    rets, cures, toxs = [], [], []
    for k in range(args.seeds):  # tuning seeds 10000, 20000, ... never coincide with final seeds 0-4
        model = train_one(cfg, k)
        runs = [run_policy(env, None, seed=VAL_SEED0 + i, sb3_model=model) for i in range(N_VAL)]
        rets.append(np.mean([r["return"] for r in runs]))
        cures.append(np.mean([r["outcome"] == "cure" for r in runs]))
        toxs.append(np.mean([r["outcome"] == "toxicity" for r in runs]))
    trial.set_user_attr("cure_rate", float(np.mean(cures)))
    trial.set_user_attr("tox_rate", float(np.mean(toxs)))
    trial.set_user_attr("return_per_seed", [float(x) for x in rets])
    return float(np.mean(rets))


os.makedirs("tuning", exist_ok=True)
if args.worker > 0:
    time.sleep(15 * args.worker)  # let worker 0 create the study and enqueue the defaults
study = optuna.create_study(
    direction="maximize", study_name=study_name,
    storage=f"sqlite:///tuning/{study_name}.db", load_if_exists=True,
    sampler=optuna.samplers.TPESampler(seed=args.worker, n_startup_trials=6),
)
if args.worker == 0 and len(study.trials) == 0:
    if args.algo == "TAB":
        study.enqueue_trial({k: tabular.DEFAULTS[k] for k in ("alpha", "eps_end", "explore_frac", "grid")})
    else:
        study.enqueue_trial(DEFAULTS[args.algo])
study.optimize(objective, callbacks=[MaxTrialsCallback(args.trials, states=None)])

done = [t for t in study.trials if t.state == TrialState.COMPLETE]
if len(done) >= args.trials or args.worker == 0:
    best = study.best_trial
    params = dict(best.params)
    if args.algo == "TAB":
        params["gamma"] = 0.99
    print("best value", best.value, params, best.user_attrs)
    with open(f"tuning/best_{study_name}.json", "w") as f:
        json.dump(params, f, indent=2)
    study.trials_dataframe().to_csv(f"tuning/trials_{study_name}.csv", index=False)
