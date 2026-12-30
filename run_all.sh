#!/usr/bin/env bash
# Full pipeline that produces every number and figure in the report:
#   tests -> tuning (per experiment, 2 seeds/trial, full budget) -> training (5 seeds)
#   -> evaluation on 300 test patients -> analysis and figures.
# Jobs inside a stage run in parallel; the script stops at the first failing stage.
#   JOBS=6 bash run_all.sh                    full run (about 2 hours on a 10-core laptop)
#   STAGES="tune" bash run_all.sh             only one stage (tests | dp | tune | train | eval)
#   SMOKE=1 bash run_all.sh                   2-minute smoke test with tiny budgets (no results kept)
set -euo pipefail
JOBS=${JOBS:-6}
PY=${PY:-python}
STAGES=${STAGES:-"tests dp tune train eval"}
SEEDS="0 1 2 3 4"
mkdir -p logs/jobs

run_stage() {  # run every line of stdin as a shell command, JOBS at a time, one log per job
  local fails
  fails=$(tr '\n' '\0' | xargs -0 -P "$JOBS" -n 1 sh -c \
    'f="logs/jobs/$(printf %s "$0" | cut -d" " -f2- | tr -c "A-Za-z0-9" _ | cut -c1-150).log";
     start=$(date +%s); eval "$0" > "$f" 2>&1 && echo "done $(( $(date +%s) - start ))s: $0" >&2 || echo "FAILED: $0 (see $f)"')
  if [ -n "$fails" ]; then echo "$fails"; exit 1; fi
}
has() { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac; }

if [ "${SMOKE:-0}" = 1 ]; then  # tiny end-to-end check of every entry point, in a temp copy
  PY=$(cd "$(dirname "$PY")" 2>/dev/null && pwd)/$(basename "$PY"); [ -x "$PY" ] || PY=$(command -v python)
  T=$(mktemp -d); cp -R ./*.py tests pytest.ini "$T"/; cd "$T"; mkdir -p logs/jobs
  "$PY" -m pytest -q
  "$PY" tabular.py --algo DynaQ --exp E1 --episodes 50 --seed 0
  "$PY" train.py --exp E3 --algo A2C --name A2C-trace --steps 2000 --seed 0
  "$PY" train.py --exp E1 --algo DDQN --steps 6000 --seed 0
  "$PY" train.py --exp E1 --algo REINFORCE --steps 2000 --seed 0
  "$PY" dp_oracle.py --exp E1 --n 3
  "$PY" identify.py --exp E2 --n 2
  "$PY" train.py --exp E3 --algo A2C --name A2C-ident --steps 2000 --seed 0
  echo "smoke test passed ($T)"; exit 0
fi

# ---- tests --------------------------------------------------------------------------------
has tests && $PY -m pytest -q

# ---- DP reference (E3 has the same patients as E2; the planner sees the full state) -------
has dp && printf '%s\n' "$PY dp_oracle.py --exp E1" "$PY dp_oracle.py --exp E2" | run_stage

# ---- tuning: one Optuna study per (agent, experiment); longest first ----------------------
# DQN and Double DQN share the DQN study in E1/E2 (so they differ only in the target);
# in E3 Double DQN is tuned directly, with and without the dose-trace agent state.
# The tabular family shares one study per experiment (tuned with Q-learning).
if has tune; then
{
  echo "$PY tune.py --algo DQN --exp E2 --trials 10"
  echo "$PY tune.py --algo DDQN --exp E3 --trials 8"
  echo "$PY tune.py --algo DDQN --exp E3 --name DDQN-trace --trials 8"
  echo "$PY tune.py --algo DQN --exp E1 --trials 10"
  echo "$PY tune.py --algo TAB --exp E1 --trials 10"
  echo "$PY tune.py --algo TAB --exp E2 --trials 10"
  echo "$PY tune.py --algo A2C --exp E2 --trials 10"
  echo "$PY tune.py --algo TAB --exp E3 --trials 8"
  echo "$PY tune.py --algo REINFORCE --exp E2 --trials 8"
  echo "$PY tune.py --algo A2C --exp E1 --trials 14"
  for lab in A2C A2C-hist A2C-trace A2C-drug A2C-ident; do echo "$PY tune.py --algo A2C --exp E3 --name $lab --trials 8"; done
  echo "$PY tune.py --algo REINFORCE --exp E1 --trials 10"
} | run_stage
$PY plot_tuning.py
fi

# ---- training: 5 seeds per agent ----------------------------------------------------------
if has train; then
{
  for s in $SEEDS; do
    for e in E1 E2 E3; do
      st=$([ $e = E1 ] && echo 200000 || echo 300000)
      for a in QL SARSA ExpSARSA DoubleQL; do
        echo "$PY tabular.py --algo $a --exp $e --episodes 15000 --seed $s --config tuning/best_TAB_$e.json"
      done
      echo "$PY tabular.py --algo DynaQ --exp $e --episodes 3000 --seed $s --config tuning/best_TAB_$e.json"
      if [ $e != E3 ]; then
        for a in DQN DDQN; do echo "$PY train.py --exp $e --algo $a --steps $st --seed $s --config tuning/best_DQN_$e.json"; done
        echo "$PY train.py --exp $e --algo A2C --steps $st --seed $s --config tuning/best_A2C_$e.json"
        echo "$PY train.py --exp $e --algo REINFORCE --steps $st --seed $s --config tuning/best_REINFORCE_$e.json"
      fi
    done
    # E1: untuned defaults, to measure what tuning bought
    echo "$PY train.py --exp E1 --algo A2C --name A2C-default --steps 200000 --seed $s"
    echo "$PY train.py --exp E1 --algo REINFORCE --name REINFORCE-default --steps 200000 --seed $s"
    # E2: reward ablation, toxicity penalty 3 and 30 (default 10)
    for pen in 3 30; do
      echo "$PY train.py --exp E2 --algo A2C --name A2C-tox$pen --env '{\"fail_penalty\": $pen}' --steps 300000 --seed $s --config tuning/best_A2C_E2.json"
    done
    # E3: agent states, each with its own tuned configuration (Sections 5.7-5.8)
    for lab in A2C A2C-hist A2C-trace A2C-drug A2C-ident; do
      echo "$PY train.py --exp E3 --algo A2C --name $lab --steps 300000 --seed $s --config tuning/best_${lab}_E3.json"
    done
    # E2 information experiment: same algorithm and hyperparameters, only four extra inputs
    echo "$PY train.py --exp E2 --algo A2C --name A2C-ident --steps 300000 --seed $s --config tuning/best_A2C_E2.json"
    for lab in DDQN DDQN-trace; do
      echo "$PY train.py --exp E3 --algo DDQN --name $lab --steps 300000 --seed $s --config tuning/best_${lab}_E3.json"
    done
    # E4: published benchmark model; all nine algorithms with their E1-tuned settings (transfer)
    for a in QL SARSA ExpSARSA DoubleQL; do
      echo "$PY tabular.py --algo $a --exp E4 --episodes 15000 --seed $s --config tuning/best_TAB_E1.json"
    done
    echo "$PY tabular.py --algo DynaQ --exp E4 --episodes 3000 --seed $s --config tuning/best_TAB_E1.json"
    for a in DQN DDQN; do echo "$PY train.py --exp E4 --algo $a --steps 300000 --seed $s --config tuning/best_DQN_E1.json"; done
    echo "$PY train.py --exp E4 --algo A2C --steps 300000 --seed $s --config tuning/best_A2C_E1.json"
    echo "$PY train.py --exp E4 --algo REINFORCE --steps 300000 --seed $s --config tuning/best_REINFORCE_E1.json"
  done
  # seeds 5-9: the agent-state comparisons of Sections 5.7-5.8 use 10 seeds, they vary a lot
  for s in 5 6 7 8 9; do
    for lab in A2C A2C-hist A2C-trace A2C-drug A2C-ident; do
      echo "$PY train.py --exp E3 --algo A2C --name $lab --steps 300000 --seed $s --config tuning/best_${lab}_E3.json"
    done
    echo "$PY train.py --exp E2 --algo A2C --name A2C-ident --steps 300000 --seed $s --config tuning/best_A2C_E2.json"
    echo "$PY train.py --exp E2 --algo A2C --steps 300000 --seed $s --config tuning/best_A2C_E2.json"
  done
  # certainty-equivalent planner: one deterministic run over the 300 E2 test patients
  echo "$PY identify.py --exp E2"
} | run_stage
fi

# ---- evaluation, statistics and figures ---------------------------------------------------
if has eval; then
  for e in E1 E2 E3 E4; do $PY evaluate.py --exp $e --workers "$JOBS"; done
  $PY plot_tuning.py
  $PY plot_e1_grouped.py          # grouped E1 chart used by the slides
  $PY analysis.py
fi
# report and slides: print docs/report.html and docs/slides.html to PDF (e.g. headless Chrome)
