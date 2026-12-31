#!/usr/bin/env bash
# 在服务器上训练 Transformer（固定使用空闲的 GPU1）
set -e
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
PY=${PY:-/data/deeplearning_hw/venv/bin/python}
mkdir -p results checkpoints data
exec "$PY" train.py "$@"
