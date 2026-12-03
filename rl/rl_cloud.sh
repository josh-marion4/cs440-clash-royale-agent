#!/bin/bash
# BC warm start + PPO on a cloud pod (2026-12-02 retrain after the sim fixes). Env: TAG, STEPS, ENVS, PROCS.
set -euo pipefail
cd "$(dirname "$0")/.."  # project root
TAG=${TAG:-2}; STEPS=${STEPS:-8000000}; ENVS=${ENVS:-16}; PROCS=${PROCS:-16}
echo "== BC ($(date -u))"
[ -f rl_runs/bc$TAG/model.zip ] || python rl/train_bc.py --games 1200 --procs $PROCS --out rl_runs/bc$TAG
echo "== PPO ($(date -u))"
python rl/train_rl.py --noise --init rl_runs/bc$TAG/model.zip --out rl_runs/ppo_bc$TAG --steps $STEPS --envs $ENVS
tar czf rl_results$TAG.tar.gz rl_runs/bc$TAG rl_runs/ppo_bc$TAG
echo "== DONE ($(date -u))"
