"""Embed a trained tabular agent in docs/demo.html, the interactive browser demo.

The page implements the ODE model and the discretisation in JavaScript. Its patients come
from a JavaScript generator and are different from the project's test patients.

Usage: python make_demo.py [--model models/E1/ExpSARSA_s0.npz] [--name "Expected Sarsa"]
"""
import argparse
import json
import re

from tabular import GRIDS, TabularAgent

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/E1/ExpSARSA_s0.npz")
ap.add_argument("--name", default="Expected Sarsa")
args = ap.parse_args()

agent = TabularAgent.load(args.model)
assert agent.layout == "full", "the demo needs a full-observation (E1/E2) agent"
actions = agent.Q.argmax(-1).ravel().tolist()  # unvisited cells (all zeros) give dose 0
policy = json.dumps(dict(grid=list(GRIDS[agent.grid]), actions=actions), separators=(",", ":"))

with open("docs/demo.html", encoding="utf-8") as f:
    html = f.read()
html = re.sub(r"^const AGENT = .*;$", lambda _: f"const AGENT = {json.dumps(args.name)};", html, flags=re.M)
html = re.sub(r"^const POLICY = .*;$", lambda _: f"const POLICY = {policy};", html, flags=re.M)
with open("docs/demo.html", "w", encoding="utf-8") as f:
    f.write(html)
print(f"docs/demo.html updated ({agent.grid} grid, {len(actions)} cells)")
