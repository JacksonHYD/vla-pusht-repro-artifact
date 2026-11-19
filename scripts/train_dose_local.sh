#!/usr/bin/env bash
# crop 剂量-反应（#29）· 本机版：64 / 72 / 84 / 96 四个裁剪尺寸，其余与 crop_only 逐字一致。
#
# 为什么有本机版：A10 那台机器会时段性冻结，实测 13.6 小时墙钟只跑了 27 分钟的计算，
# 四臂按那个速度要五天。4060 慢是慢（每臂 7.6 h），但它不会偷偷停下来。
#
# 用法（WSL 里，前台跑，终端别关）：
#   bash /mnt/f/vla/train_dose_local.sh                 # 依次跑四个，约 30 小时
#   CROPS="64 96" bash /mnt/f/vla/train_dose_local.sh   # 只跑两端
# 断点安全：已完成（checkpoints/120000 在）跳过；中断后重跑同一条命令即从最后存档续训。
#
# 设计上的弱点（写论文时要说）：每个尺寸只有 1 个训练种子（100000）。已知种子 sd ≈ 5pp，
# 相邻裁剪尺寸的差异可能只有几个点，所以这条曲线只能看趋势，不能逐点比较。
set -uo pipefail

source ~/miniconda3/etc/profile.d/conda.sh || exit 1
conda activate lerobot
export SDL_VIDEODRIVER=dummy MPLBACKEND=Agg PYTHONNOUSERSITE=1

OUT_ROOT=${OUT_ROOT:-/mnt/f/vla/outputs/train}
LOG_DIR=${LOG_DIR:-/mnt/f/vla}
STEPS=${STEPS:-120000}
SEED=${SEED:-100000}
SEEDK=$((SEED / 1000))   # 输出目录名里的种子标记，如 100000 -> 100k
CROPS=${CROPS:-"64 72 84 96"}
SAVE_FREQ=${SAVE_FREQ:-20000}   # 每 40 分钟一个存档，中断最多丢这么久
# 本机数据集在缓存里，给 root 可以跳过 HF 的 revision 解析
DATASET_ROOT=${DATASET_ROOT:-$(ls -d ~/.cache/huggingface/lerobot/hub/datasets--lerobot--pusht/snapshots/*/ 2>/dev/null | head -1)}
DATASET_ROOT=${DATASET_ROOT%/}
DS_ARGS=()
[ -n "${DATASET_ROOT:-}" ] && DS_ARGS=(--dataset.root="$DATASET_ROOT")

latest_step () {
  local link="$1/checkpoints/last" t
  [ -L "$link" ] || { echo 0; return; }
  t=$(readlink "$link"); t=${t##*/}
  echo $((10#${t:-0}))
}

for C in $CROPS; do
  NAME="dp_crop${C}_s${SEEDK}k"
  OUT="$OUT_ROOT/$NAME"
  LOG="$LOG_DIR/${NAME}.log"
  FINAL="$OUT/checkpoints/$(printf '%06d' "$STEPS")/pretrained_model"
  if [ -f "$FINAL/train_config.json" ]; then
    echo "  $NAME 已完成，跳过"
    continue
  fi

  cur=$(latest_step "$OUT")
  RESUME=()
  if [ "$cur" -gt 0 ]; then
    CP="$OUT/checkpoints/$(printf '%06d' "$cur")/pretrained_model/train_config.json"
    echo "  $NAME 从 $cur 步续训"
    RESUME=(--config_path="$CP" --resume=true)
  else
    echo "  $NAME 从头开始"
  fi

  echo "=== crop=$C  开始 $(date '+%F %T') ==="
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True lerobot-train \
    --dataset.repo_id=lerobot/pusht \
    ${DS_ARGS[@]+"${DS_ARGS[@]}"} \
    --policy.type=diffusion \
    --policy.horizon=16 \
    --policy.n_action_steps=8 \
    --policy.device=cuda \
    --policy.crop_shape="[$C,$C]" \
    --policy.push_to_hub=false \
    --batch_size=64 \
    --steps="$STEPS" --save_freq="$SAVE_FREQ" --seed="$SEED" \
    --wandb.enable=false \
    ${RESUME[@]+"${RESUME[@]}"} \
    --output_dir="$OUT" 2>&1 | tee -a "$LOG"

  # 精简：只留最终存档的 pretrained_model
  LAST="$OUT/checkpoints/$(printf '%06d' "$STEPS")"
  if [ -f "$LAST/pretrained_model/train_config.json" ]; then
    for d in "$OUT"/checkpoints/[0-9]*; do [ "$d" = "$LAST" ] || rm -rf "$d"; done
    rm -rf "$LAST/training_state"
    echo "  crop=$C 完成并精简 → $(du -sh "$OUT" 2>/dev/null | cut -f1)"
  else
    echo "  crop=$C 未完成，保留中间存档（重跑本脚本会续训）"
  fi
done

echo "=== 结束 $(date '+%F %T') ==="