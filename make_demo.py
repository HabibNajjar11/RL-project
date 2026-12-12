"""Build docs/demo.html: an interactive browser demo of the patient model in which you dose a
simulated patient yourself and compare with fixed protocols and a learned tabular agent.

The greedy action of every grid cell of a trained E1 tabular agent is embedded as JSON, and
the page re-implements the ODE model (RK4, 20 sub-steps) and the discretization in JavaScript.
The demo's random patients come from a JavaScript generator, not from the project's test seeds.

Usage: python make_demo.py [--model models/E1/ExpSARSA_s0.npz]
"""
import argparse
import itertools
import json

import numpy as np

from tabular import GRIDS, TabularAgent

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/E1/ExpSARSA_s0.npz")
ap.add_argument("--name", default="Expected Sarsa")
args = ap.parse_args()

agent = TabularAgent.load(args.model)
assert agent.layout == "full", "the demo uses a full-observation (E1/E2) agent"
shape = agent.Q.shape[:-1]
greedy = agent.Q.argmax(-1)
visited = np.abs(agent.Q).sum(-1) > 0
greedy[~visited] = 0  # unvisited cells: no dose (as in the policy maps)
actions = [int(greedy[idx]) for idx in itertools.product(*[range(n) for n in shape])]
policy = dict(grid=list(GRIDS[agent.grid]), actions=actions)
assert [n + 0 for n in policy["grid"]] == list(shape)

html = open("docs/demo_template.html").read()
html = html.replace("__POLICY_JSON__", json.dumps(policy, separators=(",", ":"))).replace("__AGENT_NAME__", args.name)
with open("docs/demo.html", "w") as f:
    f.write(html)
print(f"docs/demo.html written ({agent.grid} grid, {len(actions)} cells, {visited.mean():.0%} visited)")
