#!/usr/bin/env bash
# Full pipeline that produced every number and figure in the report:
#   tuning -> training (E1-E3, 3 seeds) -> evaluation -> analysis and figures.
# Jobs inside a stage run in parallel.  About 1 hour on a 4-core laptop, no GPU.
#   JOBS=4 bash run_all.sh
set -euo pipefail
JOBS=${JOBS:-4}
PY=${PY:-python}
SEEDS="0 1 2"
mkdir -p logs/jobs
run_stage() {  # run every line of stdin as a shell command, JOBS at a time, one log per job
  tr '\n' '\0' | xargs -0 -P "$JOBS" -n 1 sh -c \
    'f="logs/jobs/$(printf %s "$0" | cut -d" " -f2- | tr -c "A-Za-z0-9" _ | cut -c1-150).log";
     eval "$0" > "$f" 2>&1 && echo "done:   $0" || echo "FAILED: $0 (see $f)"'
}

# ---- Stage 1: DP reference, tuning, and everything that needs no new tuning --------------
# (DQN was tuned with tune.py in an earlier version: tuning/best_DQN.json, trials_DQN.csv.
#  Double DQN deliberately reuses those settings so that only the target differs.)
{
  echo "$PY dp_oracle.py --exp E1"
  echo "$PY dp_oracle.py --exp E2"          # E3 has the same patients; the planner sees the full state
  echo "$PY tune.py --algo A2C --trials 10 --steps 100000"
  echo "$PY tune.py --algo REINFORCE --trials 8 --steps 100000"
  for s in $SEEDS; do
    # E1: tabular family, deep value-based, untuned policy-gradient defaults
    for a in QL SARSA ExpSARSA DoubleQL; do echo "$PY tabular.py --algo $a --exp E1 --episodes 15000 --seed $s"; done
    echo "$PY tabular.py --algo DynaQ --exp E1 --episodes 3000 --seed $s"
    for a in DQN DDQN; do echo "$PY train.py --exp E1 --algo $a --steps 200000 --seed $s --config tuning/best_DQN.json"; done
    echo "$PY train.py --exp E1 --algo A2C --name A2C-default --steps 200000 --seed $s"
    echo "$PY train.py --exp E1 --algo REINFORCE --name REINFORCE-default --steps 200000 --seed $s"
    # E2
    for a in DQN DDQN; do echo "$PY train.py --exp E2 --algo $a --steps 300000 --seed $s --config tuning/best_DQN.json"; done
    for a in QL DoubleQL; do echo "$PY tabular.py --algo $a --exp E2 --episodes 15000 --seed $s"; done
    echo "$PY tabular.py --algo DynaQ --exp E2 --episodes 3000 --seed $s"
    # E3
    for lab in DDQN DDQN-trace; do echo "$PY train.py --exp E3 --algo DDQN --name $lab --steps 300000 --seed $s --config tuning/best_DQN.json"; done
    for a in QL DoubleQL; do echo "$PY tabular.py --algo $a --exp E3 --episodes 15000 --seed $s"; done
  done
} | run_stage

# ---- Stage 2: agents that use the stage-1 tuning results -----------------------------------
{
  for s in $SEEDS; do
    echo "$PY train.py --exp E1 --algo A2C --steps 200000 --seed $s --config tuning/best_A2C.json"
    echo "$PY train.py --exp E1 --algo REINFORCE --steps 200000 --seed $s --config tuning/best_REINFORCE.json"
    echo "$PY train.py --exp E2 --algo A2C --steps 300000 --seed $s --config tuning/best_A2C.json"
    echo "$PY train.py --exp E2 --algo REINFORCE --steps 300000 --seed $s --config tuning/best_REINFORCE.json"
    # reward ablation on E2: toxicity penalty 3 and 30 (default 10)
    for pen in 3 30; do
      echo "$PY train.py --exp E2 --algo A2C --name A2C-tox$pen --env '{\"fail_penalty\": $pen}' --steps 300000 --seed $s --config tuning/best_A2C.json"
    done
    # E3: three agent states for A2C
    for lab in A2C A2C-hist A2C-trace; do
      echo "$PY train.py --exp E3 --algo A2C --name $lab --steps 300000 --seed $s --config tuning/best_A2C.json"
    done
  done
} | run_stage

# ---- Stage 3: evaluation on the 300 test patients, statistics and figures ------------------
for e in E1 E2 E3; do $PY evaluate.py --exp $e --workers "$JOBS"; done
$PY plot_tuning.py
$PY analysis.py
# report and slides: print docs/report.html and docs/slides.html to PDF (e.g. headless Chrome)
