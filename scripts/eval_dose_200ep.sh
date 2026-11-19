#!/usr/bin/env bash
# crop 剂量-反应的评测：64 / 72 / 84 / 96 四臂，各 200 局，协议与 2×2 主表逐字相同。
#
# 用法（WSL 里，前台跑）：
#   bash /mnt/f/vla/eval_dose_200ep.sh 2>&1 | tee /mnt/f/vla/eval_dose.log
#
# 四个模型 × 200 局 × 约 6 秒/局 ≈ 65 分钟。已评过的自动跳过，权重没下载的也跳过并提示。
#
# ============ 协议（改任何一项都会让结果和主表不可比）============
#   --env.episode_length=300     回合上限 300 步
#   --eval.n_episodes=200        每臂 200 局，Wilson 半宽约 ±6.5pp
#   --eval.batch_size=22         22 个环境同步跑（batch=1 要慢 9 倍）
#   --eval.use_async_envs=false  必须关：spawn 的子进程不继承 gym_pusht 注册
#   --policy.n_action_steps=8    DP 预测 16 步、执行 8 步后重规划
#   --seed=1000                  与所有历史评测同一批初始状态，四臂之间可逐局配对
set -uo pipefail

source ~/miniconda3/etc/profile.d/conda.sh || exit 1
conda activate lerobot
export SDL_VIDEODRIVER=dummy MPLBACKEND=Agg PYTHONNOUSERSITE=1

T=/mnt/f/vla/outputs/train
E=/mnt/f/vla/outputs/eval
N_EP=${N_EP:-200}
CROPS=${CROPS:-"64 72 84 96"}
CK=checkpoints/120000/pretrained_model

for c in $CROPS; do
  NAME="dp_crop${c}_s100k"
  SRC="$T/$NAME/$CK"
  OUT="$E/${NAME}_200"
  if [ -f "$OUT/eval_info.json" ]; then echo "  跳过 crop=$c（已评）"; continue; fi
  if [ ! -d "$SRC" ]; then echo "  !! 跳过 crop=$c：权重不在 $SRC"; continue; fi

  echo "=== crop=$c  $N_EP 局  $(date '+%F %T') ==="
  lerobot-eval \
    --policy.path="$SRC" \
    --env.type=pusht \
    --env.episode_length=300 \
    --eval.n_episodes="$N_EP" \
    --eval.batch_size=22 \
    --eval.use_async_envs=false \
    --policy.n_action_steps=8 \
    --seed=1000 \
    --output_dir="$OUT" > /dev/null 2>&1

  PYTHONNOUSERSITE=1 python3 -c "
import json
o=json.load(open('$OUT/eval_info.json'))['overall']
print('  crop=$c  %.1f%%  (%d 局)' % (o['pc_success'], o['n_episodes']))
"
done

echo
echo "=== 汇总 ==="
PYTHONNOUSERSITE=1 python3 -c "
import json,glob,os
for f in sorted(glob.glob('/mnt/f/vla/outputs/eval/dp_crop*_s100k_200/eval_info.json'),
                key=lambda p:int(os.path.basename(os.path.dirname(p)).split('crop')[1].split('_')[0])):
    name=os.path.basename(os.path.dirname(f))
    o=json.load(open(f))['overall']
    print('  %-22s %5.1f%%  %d 局' % (name, o['pc_success'], o['n_episodes']))
"