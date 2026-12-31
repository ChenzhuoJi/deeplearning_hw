#!/usr/bin/env bash
# 服务器（10.40.13.232）上启动 Ollama 的脚本。
# 说明：
#   - 服务器有两张 A100 40GB，GPU0 常被其他训练任务占用，因此固定 CUDA_VISIBLE_DEVICES=1（A100-PCIE-40GB）。
#   - 只监听 127.0.0.1:11434，本机 Windows 通过 SSH 隧道访问（scripts/connect.ps1）。
#   - 模型与相关文件全部放在 /data 盘（根分区空间紧张）。
export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_MODELS=/data/deeplearning_hw/ollama_models
export CUDA_VISIBLE_DEVICES=1
export OLLAMA_KEEP_ALIVE=30m
export OLLAMA_MAX_LOADED_MODELS=3
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_VULKAN=false
export OLLAMA_FLASH_ATTENTION=1
export HOME=/home/ubuntu
BIN=/data/deeplearning_hw/ollama/dist/bin/ollama
LOG=/data/deeplearning_hw/logs/ollama.log
if pgrep -f "ollama serve" >/dev/null; then echo "ollama already running"; exit 0; fi
cd /data/deeplearning_hw
setsid nohup "$BIN" serve >> "$LOG" 2>&1 < /dev/null &
sleep 3
curl -s -m 5 http://127.0.0.1:11434/api/version && echo
