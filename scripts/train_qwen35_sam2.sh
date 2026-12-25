#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
MODE="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

export PYTHONPATH="$PWD/src"
export XIAOMI_LENS_DECODER_ATTN=sdpa
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PYTHON_BIN="/home/yukun80/miniconda3/envs/qwen3vl/bin/python"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GDAL_PAM_ENABLED=NO
export CUBLAS_WORKSPACE_CONFIG=:4096:8
case "$MODE" in
  demo-v2)
    umask 077
    exec "$PYTHON_BIN" -m xiaomi_lens.train.qwen35_sam2_train --demo-v2 "$@"
    ;;
  stage1)
    exec "$PYTHON_BIN" -m xiaomi_lens.train.qwen35_sam2_train \
      --config configs/qwen35_sam2_stage1.yaml \
      "$@"
    ;;
  stage2b)
    exec "$PYTHON_BIN" -m xiaomi_lens.train.qwen35_sam2_train --config configs/qwen35_sam2_stage2.yaml --stage2b "$@"
    ;;
  stage2)
    exec "$PYTHON_BIN" -m xiaomi_lens.train.qwen35_sam2_train \
      --config configs/qwen35_sam2_stage2.yaml \
      "$@"
    ;;
  eval-val)
    exec "$PYTHON_BIN" -m xiaomi_lens.train.qwen35_sam2_train \
      --config configs/qwen35_sam2_stage2.yaml \
      --eval-val \
      "$@"
    ;;
  smoke-official)
    RUN=$(mktemp -d outputs/anymod_smoke_official.XXXXXXXX)
    "$PYTHON_BIN" -m xiaomi_lens.train.qwen35_sam2_train \
      --config configs/qwen35_sam2_stage1.yaml \
      --grad-accum 1 \
      --max-steps 2 \
      --val-limit 2 \
      --repeat-first-sample \
      --output "$RUN/stage1" \
      "$@"
    "$PYTHON_BIN" -m xiaomi_lens.train.qwen35_sam2_train \
      --config configs/qwen35_sam2_stage2.yaml \
      --stage1-checkpoint "$RUN/stage1"/best.pt \
      --grad-accum 1 \
      --max-steps 2 \
      --val-limit 4 \
      --repeat-first-sample \
      --output "$RUN/stage2" \
      "$@"
    "$PYTHON_BIN" -m xiaomi_lens.train.qwen35_sam2_train \
      --config configs/qwen35_sam2_stage2.yaml \
      --resume "$RUN/stage2"/last.pt \
      --grad-accum 1 \
      --max-steps 3 \
      --skip-val \
      --repeat-first-sample \
      --output "$RUN/stage2" \
      "$@"
    exec "$PYTHON_BIN" -m xiaomi_lens.train.qwen35_sam2_train \
      --config configs/qwen35_sam2_stage2.yaml \
      --eval-val \
      --checkpoint "$RUN/stage2"/best.pt \
      --val-limit 4 \
      --output "$RUN/stage2"
    ;;
  smoke)
    RUN=$(mktemp -d outputs/anymod_smoke.XXXXXXXX)
    "$PYTHON_BIN" -m xiaomi_lens.train.qwen35_sam2_train \
      --config configs/qwen35_sam2_stage1.yaml \
      --qwen-model checkpoints/Xiaomi-Lens-0 \
      --sam2-backend light_proxy \
      --grad-accum 1 \
      --max-steps 2 \
      --skip-val \
      --repeat-first-sample \
      --output "$RUN/stage1" \
      "$@"
    exec "$PYTHON_BIN" -m xiaomi_lens.train.qwen35_sam2_train \
      --config configs/qwen35_sam2_stage2.yaml \
      --qwen-model checkpoints/Xiaomi-Lens-0 \
      --sam2-backend light_proxy \
      --stage1-checkpoint "$RUN/stage1"/best.pt \
      --allow-missing-supplement \
      --grad-accum 1 \
      --max-steps 2 \
      --skip-val \
      --repeat-first-sample \
      --output "$RUN/stage2" \
      "$@"
    ;;
  *)
    echo "用法: $0 {demo-v2|stage1|stage2|stage2b|eval-val|smoke-official|smoke} [额外参数...]"
    echo "  demo-v2        可复查的小样本推理"
    echo "  stage2b        显式启用两步偏好检查"
    echo "  stage1         : 启动 Stage 1 正式单卡训练（仅光学分割）"
    echo "  stage2         : 启动 Stage 2 正式单卡训练（按可用观测精调）"
    echo "  eval-val       : 仅在无泄漏内部验证集复核已训权重三项达标指标"
    echo "  smoke-official : 使用官方 Qwen3.5-4B + SAM-2.1 跑通 Stage 1/2 冒烟、断点续训与验证闭环"
    echo "  smoke          : 使用本地过渡底座 + light_proxy 跑轻量化显存冒烟"
    exit 1
    ;;
esac
