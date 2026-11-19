#!/usr/bin/env bash
# LIBERO 训练（云端版）：把 60k 步的三臂跑完，验证「recipe 崩溃是欠训练还是配置不可移植」。
#
# 前提：先把这个仓库里的 data/libero（1.9 GB，LeRobot 格式）传上来
#       scp/网页上传到 /mnt/workspace/data/libero，检查 meta/info.json 存在。
#
# 用法（容器里，输出只进文件，**不要接 tee**——网页终端不读管道会卡死训练）：
#   cd /mnt/workspace && export DATA=/mnt/workspace/data/libero
#   setsid bash cloud/train_libero.sh > /mnt/workspace/libero_train.log 2>&1 < /dev/null &
#   看进度：tr '\r' '\n' < /mnt/workspace/logs/libero_*.log | grep -a Training | tail -1
#
# 三个臂：
#   recipe224  crop 224 + GN + 从零骨干   ← 关键，20k 时只有 5%
#   gn         GN + 从零骨干，无 crop     ← 分离「GN/骨干」与「crop」
#   default    全默认                     ← 同时长的对照
#
# 为什么重训而不是续训：原批用 STEPS=20000，余弦学习率在 20k 处归零；
# 用 --steps=60000 续训会重建一条 60k 的余弦并从中段接上，LR 会跳回高位——
# 那不是"同一条曲线练更久"。所以从零重跑 60k，四臂才有可比性。
set -uo pipefail

source /opt/conda/etc/profile.d/conda.sh
conda activate lerobot 2>/dev/null || true
export SDL_VIDEODRIVER=dummy MPLBACKEND=Agg

DATA=${DATA:-/mnt/workspace/data/libero}
OUT_ROOT=${OUT_ROOT:-/mnt/workspace/out}
LOGDIR=${LOGDIR:-/mnt/workspace/logs}
SEED=${SEED:-100000}
SEEDK=$((SEED / 1000))
STEPS=${STEPS:-60000}
BATCH=${BATCH:-16}
SAVE_FREQ=${SAVE_FREQ:-10000}
PLAN=${PLAN:-"recipe224:60000 gn:60000 default:60000"}
mkdir -p "$LOGDIR" "$OUT_ROOT"

[ -f "$DATA/meta/info.json" ] || { echo "!! 找不到 $DATA/meta/info.json，先上传 data/libero"; exit 1; }
echo "数据: $DATA"
python3 -c "
import json;d=json.load(open('$DATA/meta/info.json'))
print('  %d 集 / %d 帧' % (d['total_episodes'], d['total_frames']))"

for item in $PLAN; do
  cfg=${item%%:*}; steps=${item##*:}
  NAME="libero_${cfg}_s${SEEDK}k_${steps%000}k"
  OUT="$OUT_ROOT/$NAME"
  LOG="$LOGDIR/$NAME.log"
  FINAL="$OUT/checkpoints/$(printf '%06d' "$steps")/pretrained_model"
  if [ -f "$FINAL/train_config.json" ]; then echo "  跳过 $NAME（已完成）"; continue; fi

  EXTRA=()
  case "$cfg" in
    default) ;;
    crop224)    EXTRA=(--policy.crop_shape='[224,224]') ;;
    gn)         EXTRA=(--policy.use_group_norm=true --policy.pretrained_backbone_weights=null) ;;
    recipe)     EXTRA=(--policy.crop_shape='[84,84]' --policy.use_group_norm=true --policy.pretrained_backbone_weights=null) ;;
    recipe224)  EXTRA=(--policy.crop_shape='[224,224]' --policy.use_group_norm=true --policy.pretrained_backbone_weights=null) ;;
    *) echo "!! 未知配置 $cfg"; continue ;;
  esac

  echo "=== $NAME  开始 $(date '+%F %T') ==="
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True lerobot-train \
    --dataset.repo_id=lerobot/libero \
    --dataset.root="$DATA" \
    --policy.type=diffusion \
    --policy.horizon=16 \
    --policy.n_action_steps=8 \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --batch_size="$BATCH" \
    --steps="$steps" --save_freq="$SAVE_FREQ" --seed="$SEED" \
    --wandb.enable=false \
    "${EXTRA[@]}" \
    --output_dir="$OUT" >> "$LOG" 2>&1

  if [ -f "$FINAL/train_config.json" ]; then
    for d in "$OUT"/checkpoints/[0-9]*; do [ "$d" = "$(dirname "$FINAL")" ] || rm -rf "$d"; done
    rm -rf "$(dirname "$FINAL")/training_state"
    echo "  $NAME 完成并精简 → $(du -sh "$OUT" 2>/dev/null | cut -f1)"
  else
    echo "  $NAME 未完成，保留中间存档"
  fi
done
echo "=== 结束 $(date '+%F %T') ==="