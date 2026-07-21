#!/usr/bin/env bash
# 启动 step6000 真机 joint checkpoint 的 websocket policy server。
set -euo pipefail

STARVLA_ROOT="${STARVLA_ROOT:?set STARVLA_ROOT to the starVLA checkout}"
CKPT="${CKPT:-${STARVLA_ROOT}/playground/Checkpoints/so101_real_v21_qwen35_0p8b_full_joint/checkpoints/steps_10000_pytorch_model.pt}"
GPU_ID="${GPU_ID:-7}"
PORT="${PORT:-10093}"
STARVLA_PYTHON="${STARVLA_PYTHON:-/home/pengkun/.conda/envs/starVLA/bin/python}"

CKPT="${CKPT}" \
GPU_ID="${GPU_ID}" \
PORT="${PORT}" \
STARVLA_ROOT="${STARVLA_ROOT}" \
STARVLA_PYTHON="${STARVLA_PYTHON}" \
bash "${STARVLA_ROOT}/examples/desk01_real_qwenoft/eval_files/run_policy_server.sh"
