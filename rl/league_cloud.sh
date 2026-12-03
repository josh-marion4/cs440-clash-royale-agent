#!/bin/bash
# Cut-down league on a RunPod CPU pod (see train_league.py). Env: EXPL_STEPS, MAIN_STEPS, ENVS, PROCS.
set -euo pipefail
cd "$(dirname "$0")/.."  # project root
ENVS=${ENVS:-30}; PROCS=${PROCS:-30}
EXPL_STEPS=${EXPL_STEPS:-20000000}; MAIN_STEPS=${MAIN_STEPS:-20000000}
SNAP=$((EXPL_STEPS / 5))
PPO=rl_runs/ppo_bc/model.zip
echo "== A: imitation start for the enemy deck ($(date -u))"
[ -f rl_runs/bc_enemy/model.zip ] || python rl/train_league.py bc --team 1 --games 1600 --epochs 10 --procs $PROCS --out rl_runs/bc_enemy
echo "== B: exploiter (enemy deck) vs frozen ppo_bc ($(date -u))"
[ -f rl_runs/exploiter/DONE ] || { python rl/train_league.py train --team 1 --init rl_runs/bc_enemy/model.zip \
  --pool "[{\"kind\":\"model\",\"path\":\"$PPO\",\"name\":\"ppo_bc\",\"deterministic\":true}]" \
  --eval trainer,counter,$PPO --k-trade 0.02 --k-leak 0.002 --envs $ENVS --procs $PROCS --steps $EXPL_STEPS \
  --snap-every $SNAP --eval-every 2000000 --out rl_runs/exploiter || exit 1; touch rl_runs/exploiter/DONE; }
echo "== C: main agent (our deck) vs bots + exploiter snapshots, PFSP ($(date -u))"
python - <<PY
import json, glob
pool = [{"kind": "trainer", "name": "trainer", "weight": 0.2, "fixed": True},
        {"kind": "counter", "name": "counter", "weight": 0.1, "fixed": True}]
snaps = sorted(glob.glob("rl_runs/exploiter/snap_*.zip")) + ["rl_runs/exploiter/model.zip"]
for s in snaps:
    pool.append({"kind": "model", "path": s, "name": "expl_" + s.split("/")[-1][:-4], "weight": 0.7 / len(snaps)})
json.dump(pool, open("rl_runs/main_pool.json", "w"), indent=1)
print(len(pool), "pool entries")
PY
[ -f rl_runs/main_league/DONE ] || { python rl/train_league.py train --team 0 --init $PPO --pool rl_runs/main_pool.json --pfsp \
  --pfsp-every 2000000 --pfsp-games 40 --eval trainer,counter,rl_runs/exploiter/model.zip --envs $ENVS --procs $PROCS \
  --steps $MAIN_STEPS --eval-every 2000000 --out rl_runs/main_league || exit 1; touch rl_runs/main_league/DONE; }
echo "== D: win matrix + Elo ($(date -u))"
SN=$(ls rl_runs/exploiter/snap_*.zip | head -2 | tail -1)
python rl/train_league.py matrix --ours $PPO,rl_runs/main_league/model.zip,trainer \
  --enemy trainer,counter,rl_runs/bc_enemy/model.zip,$SN,rl_runs/exploiter/model.zip --games 200 --procs $PROCS \
  --out rl_runs/league_eval.json
tar czf league_results.tar.gz rl_runs/bc_enemy rl_runs/exploiter rl_runs/main_league rl_runs/main_pool.json rl_runs/league_eval.json
echo "== DONE ($(date -u))"
