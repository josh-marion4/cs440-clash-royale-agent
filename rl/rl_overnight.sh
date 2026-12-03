#!/bin/bash
# Overnight PPO from scratch on the fixed sim + fitted movement (user-approved 2026-12-03).
# Phase 1: 10M steps vs TrainerBot. If its last win rate is < 5%: fresh 5M-step warm-up vs RandomBot, then TrainerBot
# for the rest; otherwise continue phase 1 vs TrainerBot. Total ~60M steps.
set -uo pipefail
cd "$(dirname "$0")/.."  # project root
ENVS=${ENVS:-16}; TOTAL=${TOTAL:-60000000}
P1=10000000
echo "== phase 1: from scratch vs TrainerBot, $P1 steps ($(date -u))"
python rl/train_rl.py --noise --out rl_runs/ppo_scratch2_p1 --steps $P1 --envs $ENVS --eval-every 1000000 || exit 1
WIN=$(python -c "import json; l=[e for e in json.load(open('rl_runs/ppo_scratch2_p1/winrate.json')) if not e.get('final')]; print(max(e['win'] for e in l[-3:]))")
echo "phase 1 recent best win rate: $WIN"
if python -c "import sys; sys.exit(0 if $WIN < 0.05 else 1)"; then
  echo "== fallback: warm-up vs RandomBot, 5M steps ($(date -u))"
  python rl/train_rl.py --noise --out rl_runs/ppo_scratch2_warm --steps 5000000 --envs $ENVS --opponent random \
    --eval-every 1000000 || exit 1
  INIT=rl_runs/ppo_scratch2_warm/model.zip; REST=$((TOTAL - P1 - 5000000))
else
  INIT=rl_runs/ppo_scratch2_p1/model.zip; REST=$((TOTAL - P1))
fi
echo "== phase 2: vs TrainerBot from $INIT, $REST steps ($(date -u))"
python rl/train_rl.py --noise --init $INIT --out rl_runs/ppo_scratch2 --steps $REST --envs $ENVS --eval-every 1000000 || exit 1
python rl/train_rl.py --noise --baseline rl_runs/ppo_scratch2/model.zip --opponent counter > rl_runs/ppo_scratch2/eval_counter.txt 2>&1
tar czf rl_overnight.tar.gz rl_runs/ppo_scratch2_p1 rl_runs/ppo_scratch2_warm rl_runs/ppo_scratch2 2>/dev/null
echo "== DONE ($(date -u))"
