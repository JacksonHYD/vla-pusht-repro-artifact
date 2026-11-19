#!/usr/bin/env bash
# crop 剂量-反应（审稿追踪表 #29）：64 / 72 / 84 / 96 四个裁剪尺寸，其余配置与 crop_only 逐字一致。
#
# 用法（容器里，输出重定向到文件，**不要接 tee**）：
#   cd /mnt/workspace && export DATASET_ROOT
#   setsid bash cloud/train_dose.sh > /mnt/workspace/dose.log 2>&1 < /dev/null &
#   看进度：tail -f /mnt/workspace/logs/crop64.log
#   CROPS="72 96" ... 可以只跑其中几个
#
# ============ 为什么带 84 ============
# 论文里 crop=84 的 55.0% 是在**本机 4060** 上训的。如果只把 64/72/96 放到 A10，
# 四个点就混了两种硬件，而"换一张卡对同一个 seed 的影响"本身可能就有几个 pp——
# 正好是这个实验要分辨的量级。所以在同一张卡上重训一个 84，四个点才可比。
# 原来的 55.0% 不动，它继续作为"4060 上的 84"留在论文里。
#
# ============ 设计上的弱点（写论文时要说）============
# 每个尺寸只有 1 个训练种子（100000）。已知种子 sd ≈ 5pp，而相邻裁剪尺寸的差异可能只有几个点，
# 单种子的曲线只能看**趋势**，不能逐点比较。若趋势不单调，再给两端补第二个种子。
set -uo pipefail

source /opt/conda/etc/profile.d/conda.sh
conda activate lerobot 2>/dev/null || true
export SDL_VIDEODRIVER=dummy MPLBACKEND=Agg

OUT_ROOT=${OUT_ROOT:-/mnt/workspace/out}
LOGDIR=${LOGDIR:-/mnt/workspace/logs}
STEPS=${STEPS:-120000}
SEED=${SEED:-100000}
SEEDK=$((SEED / 1000))   # 输出目录名里的种子标记，如 100000 -> 100k
CROPS=${CROPS:-"64 72 84 96"}
# 存档间隔默认 20000（40 分钟），而不是原来那批用的 40000：
# 这台机器的容器会时段性冻结/被杀，40k 才存一次意味着每次意外最多丢 3 小时；
# 20k 把上限压到 1.5 小时，代价只是多写几次 3 GB（每个尺寸 18 GB，跑完自动精简到 1 GB）。
SAVE_FREQ=${SAVE_FREQ:-20000}
mkdir -p "$LOGDIR" "$OUT_ROOT"

DATASET_ROOT=${DATASET_ROOT:-$(ls -d "${HOME}"/.cache/huggingface/lerobot/hub/datasets--lerobot--pusht/snapshots/*/ 2>/dev/null | head -1)}
DATASET_ROOT=${DATASET_ROOT%/}
[ -d "$DATASET_ROOT/meta" ] || { echo "!! 找不到数据集快照，请设 DATASET_ROOT"; exit 1; }

echo "=== crop 剂量-反应  $(date '+%F %T')  尺寸: ${CROPS}  seed=${SEED} ==="
echo "    数据 ${DATASET_ROOT}"
echo "    输出 ${OUT_ROOT}"

for C in $CROPS; do
  OUT="${OUT_ROOT}/dp_crop${C}_s${SEEDK}k"
  LOG="${LOGDIR}/crop${C}.log"

  if [ -f "$OUT/checkpoints/$(printf '%06d' "$STEPS")/pretrained_model/train_config.json" ]; then
    echo "  跳过 crop=$C（已完成）"; continue
  fi

  RESUME=()
  LAST=$(ls -d "$OUT"/checkpoints/[0-9]* 2>/dev/null | sort -V | tail -1 || true)
  if [ -n "${LAST:-}" ]; then
    RESUME=(--config_path="$LAST/pretrained_model/train_config.json" --resume=true)
    echo "  crop=$C 从 $(basename "$LAST") 续训"
  else
    echo "  crop=$C 从头开始"
  fi

  echo "=== crop=$C  开始 $(date '+%F %T') ==="
  # 输出直接进文件，**不要接 tee 到终端**：网页终端的标签页最小化/隐藏时，
  # 没人读那个管道，缓冲区写满后 tee 阻塞，训练进程卡在写 stdout 上 → 整条训练停摆。
  # 2026-11-16~18 的两批差别就在这：队列那批重定向进文件，13 小时匀速跑完；
  # 直接起的那几个接了 tee，墙钟 13.6 小时只走了 27 分钟的计算。
  # 想看进度另开终端 tail -f "$LOG"。
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True lerobot-train \
    --dataset.repo_id=lerobot/pusht \
    --dataset.root="$DATASET_ROOT" \
    --policy.type=diffusion \
    --policy.horizon=16 \
    --policy.n_action_steps=8 \
    --policy.device=cuda \
    --policy.crop_shape="[$C,$C]" \
    --policy.push_to_hub=false \
    --batch_size=64 --num_workers=4 \
    --steps="$STEPS" --save_freq="$SAVE_FREQ" --seed="$SEED" \
    --wandb.enable=false \
    ${RESUME[@]+"${RESUME[@]}"} \
    --output_dir="$OUT" >> "$LOG" 2>&1

  # 精简：只留最终存档的 pretrained_model
  FINAL="$OUT/checkpoints/$(printf '%06d' "$STEPS")"
  if [ -f "$FINAL/pretrained_model/train_config.json" ]; then
    for d in "$OUT"/checkpoints/[0-9]*; do [ "$d" = "$FINAL" ] || rm -rf "$d"; done
    rm -rf "$FINAL/training_state"
    echo "  crop=$C 完成并精简 → $(du -sh "$OUT" 2>/dev/null | cut -f1)"
  else
    echo "  crop=$C 未完成，保留中间存档"
  fi
done

echo "=== 结束 $(date '+%F %T') ==="
echo "打包（每个约 1 GB）："
for C in $CROPS; do
  echo "  tar cf /mnt/workspace/dp_crop${C}_s${SEEDK}k.tar -C ${OUT_ROOT} dp_crop${C}_s${SEEDK}k/checkpoints/$(printf '%06d' "$STEPS")/pretrained_model"
done