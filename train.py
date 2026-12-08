"""Train a function-approximation agent (A2C, REINFORCE, DQN, DDQN) on one experiment.

The run label (--name, default = algo) decides the file names and the agent state:
labels containing 'hist' stack the last 7 observations, labels containing 'trace' add the
dose-trace agent-state update (see agents.py).

Usage:
    python train.py --exp E1 --algo A2C --steps 300000 --seed 0 --config tuning/best_A2C.json
    python train.py --exp E1 --algo DDQN --n-step 3 --name DDQN-n3 --config tuning/best_DDQN.json
    python train.py --exp E3 --algo A2C --name A2C-hist ...
    python train.py --exp E2 --algo A2C --name A2C-tox30 --env '{"fail_penalty": 30}'   # reward ablation
    (omit --config to use the hand-picked defaults in agents.py)
"""
import argparse
import json
import os

import torch

from agents import algo_of, load_config, make_model
from experiments import EXPERIMENTS

torch.set_num_threads(1)

p = argparse.ArgumentParser()
p.add_argument("--algo", choices=["A2C", "REINFORCE", "DQN", "DDQN"], default="A2C")
p.add_argument("--steps", type=int, default=300_000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--exp", choices=list(EXPERIMENTS), default="E1")
p.add_argument("--config", default=None, help="JSON file with hyperparameters")
p.add_argument("--name", default=None, help="run label used in file names (default: algo)")
p.add_argument("--n-step", type=int, default=1, help="multi-step targets for DQN/DDQN")
p.add_argument("--env", default=None, help="JSON overrides of env kwargs (reward ablations)")
args = p.parse_args()

label = args.name or args.algo
assert algo_of(label) == args.algo, f"label {label} does not start with {args.algo}"
os.makedirs(f"models/{args.exp}", exist_ok=True)
os.makedirs(f"logs/{args.exp}", exist_ok=True)
tag = f"{args.exp}/{label}_s{args.seed}"
cfg = load_config(args.algo, args.config)
if args.n_step > 1:
    cfg["n_steps"] = args.n_step
env_kwargs = dict(EXPERIMENTS[args.exp], **(json.loads(args.env) if args.env else {}))
print(tag, json.dumps(cfg), json.dumps(env_kwargs))

model = make_model(args.algo, cfg, args.seed, env_kwargs, monitor_dir=f"logs/{tag}", label=label)
model.learn(total_timesteps=args.steps)
model.save(f"models/{tag}" + (".pt" if args.algo == "REINFORCE" else ".zip"))
print("saved", tag)
