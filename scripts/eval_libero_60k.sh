#!/usr/bin/env bash
# 评 LIBERO 60k 三臂（recipe224 / gn / default），协议与 20k 那批逐字一致。
#
# 用法（本机 WSL 里，前台跑）：
#   bash /mnt/f/vla/eval_libero_60k.sh            # 每任务 2 局 = 20 局/臂，约 40–70 分钟/臂
#   N_EP=5 bash /mnt/f/vla/eval_libero_60k.sh     # 每任务 5 局 = 50 局/臂，约 3.2 小时/臂
#
# 权重没下载的臂会自动跳过并提示；评过的也会跳过，可反复运行。
set -uo pipefail

source ~/miniconda3/etc/profile.d/conda.sh || exit 1
conda activate lerobot
export SDL_VIDEODRIVER=dummy MPLBACKEND=Agg PYTHONNOUSERSITE=1

STEPS=${STEPS:-60000}
N_EP=${N_EP:-2}
TASK_IDS=${TASK_IDS:-'[0,1,2,3,4,5,6,7,8,9]'}
CKPT=$(printf '%06d' "$STEPS")
ARMS=(libero_recipe224_s100k_60k libero_gn_s100k_60k libero_default_s100k_60k)

for NAME in "${ARMS[@]}"; do
  CK="/mnt/f/vla/outputs/train/$NAME/checkpoints/$CKPT/pretrained_model"
  OUT="/mnt/f/vla/outputs/eval/${NAME}_ep${N_EP}_t10"
  if [ -f "$OUT/eval_info.json" ]; then echo "  跳过 $NAME（已评）"; continue; fi
  if [ ! -d "$CK" ]; then echo "  !! 跳过 $NAME：权重不在 $CK"; continue; fi

  echo "=== $NAME  ${N_EP} 局/任务  $(date '+%F %T') ==="
  lerobot-eval \
    --policy.path="$CK" \
    --env.type=libero \
    --env.task=libero_10 \
    --env.task_ids="$TASK_IDS" \
    --env.observation_width=256 \
    --env.observation_height=256 \
    --eval.n_episodes="$N_EP" \
    --eval.batch_size=1 \
    --eval.use_async_envs=false \
    --seed=1000 \
    --output_dir="$OUT" > /dev/null 2>&1

  PYTHONNOUSERSITE=1 python3 - "$OUT" "$NAME" <<'PY'
import json, os, sys
out, name = sys.argv[1], sys.argv[2]
f = os.path.join(out, "eval_info.json")
if not os.path.exists(f):
    print("  %-30s 没有产出 eval_info.json，见日志" % name); raise SystemExit
d = json.load(open(f))
k = sum(sum(1 for x in t["metrics"]["successes"] if x) for t in d["per_task"])
n = sum(len(t["metrics"]["successes"]) for t in d["per_task"])
print("  %-30s %3d/%d = %5.1f%%" % (name, k, n, 100.0 * k / n if n else 0.0))
PY
done

echo
echo "=== 汇总（含 20k 那批）==="
PYTHONNOUSERSITE=1 python3 - <<'PY'
import glob, json, os
rows = []
for p in sorted(glob.glob("/mnt/f/vla/outputs/eval/libero_*_ep*_t10")):
    f = os.path.join(p, "eval_info.json")
    if not os.path.exists(f):
        continue
    d = json.load(open(f))
    k = sum(sum(1 for x in t["metrics"]["successes"] if x) for t in d["per_task"])
    n = sum(len(t["metrics"]["successes"]) for t in d["per_task"])
    rows.append((os.path.basename(p), k, n))
for name, k, n in sorted(rows):
    print("  %-42s %3d/%d = %5.1f%%" % (name, k, n, 100.0 * k / n if n else 0))
PY