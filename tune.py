"""Hyperparameter search with Optuna (TPE sampler).

Each trial trains an agent for a reduced budget and scores it by the mean return on
VALIDATION patients (seeds 5000+), which are disjoint from the TEST patients (seeds 10000+)
used in evaluate.py, so the reported test results are not tuned on. Trial 0 is always the
hand-picked default configuration, so "tuned vs. default" is a fair comparison.

Usage:
    python tune.py --algo A2C  --trials 16 --steps 150000            # E1, the main study
    python tune.py --algo A2C  --exp E3 --name A2C-hist --trials 10  # E3 study for an agent state
Writes tuning/best_<study>.json and tuning/trials_<study>.csv, study = name (+ _E3 if not E1).
"""
import argparse
import json
import os

import numpy as np
import optuna
import torch

from agents import DEFAULTS, algo_of, make_env, make_model
from baselines import run_policy
from experiments import EXPERIMENTS, N_VAL, VAL_SEED0

torch.set_num_threads(1)

p = argparse.ArgumentParser()
p.add_argument("--algo", choices=["A2C", "REINFORCE", "DQN", "DDQN"], required=True)
p.add_argument("--trials", type=int, default=16)
p.add_argument("--steps", type=int, default=150_000)
p.add_argument("--exp", choices=list(EXPERIMENTS), default="E1")
p.add_argument("--name", default=None, help="run label (selects the agent state)")
args = p.parse_args()
label = args.name or args.algo
assert algo_of(label) == args.algo
study_name = label if args.exp == "E1" else f"{label}_{args.exp}"


def sample(trial):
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


def objective(trial):
    model = make_model(args.algo, sample(trial), seed=trial.number,
                       env_kwargs=EXPERIMENTS[args.exp], label=label)
    model.learn(total_timesteps=args.steps)
    env = make_env(EXPERIMENTS[args.exp], label)
    runs = [run_policy(env, None, seed=VAL_SEED0 + i, sb3_model=model) for i in range(N_VAL)]
    trial.set_user_attr("cure_rate", float(np.mean([r["outcome"] == "cure" for r in runs])))
    trial.set_user_attr("tox_rate", float(np.mean([r["outcome"] == "toxicity" for r in runs])))
    return float(np.mean([r["return"] for r in runs]))


os.makedirs("tuning", exist_ok=True)
study = optuna.create_study(
    direction="maximize", study_name=study_name,
    storage=f"sqlite:///tuning/{study_name}.db", load_if_exists=True,
    sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=6),
)
if len(study.trials) == 0:
    study.enqueue_trial(DEFAULTS[args.algo])
study.optimize(objective, n_trials=args.trials - len(study.trials))

best = study.best_trial
print("best value", best.value, best.params, best.user_attrs)
with open(f"tuning/best_{study_name}.json", "w") as f:
    json.dump(best.params, f, indent=2)
study.trials_dataframe().to_csv(f"tuning/trials_{study_name}.csv", index=False)
