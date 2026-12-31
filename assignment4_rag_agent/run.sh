#!/usr/bin/env bash
# run.sh —— 在实验室服务器上后台启动「本地文档问答 Agent」Gradio 界面（tmux 会话 a4，127.0.0.1:7862）
# 用法：bash run.sh [--no-build] [--rebuild-index]
set -euo pipefail

PROJECT_DIR="/data/deeplearning_hw/projects/assignment4_rag_agent"
PYTHON="/data/deeplearning_hw/venv/bin/python"
SESSION="a4"
HOST="127.0.0.1"
PORT="7862"
LOG_DIR="/data/deeplearning_hw/logs"
LOG_FILE="${LOG_DIR}/a4.log"

cd "${PROJECT_DIR}"
mkdir -p "${LOG_DIR}" results

# 可选：重建索引（确保使用最新文档与向量模型）
if [ "${1:-}" = "--rebuild-index" ]; then
  echo "[run.sh] 重建索引……"
  "${PYTHON}" ingest.py 2>&1 | tee results/build_index.log
fi

# 仅重启本作业独占的 tmux 会话 a4
if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "[run.sh] 关闭旧的 tmux 会话 ${SESSION}"
  tmux kill-session -t "${SESSION}"
fi

: > "${LOG_FILE}"
tmux new-session -d -s "${SESSION}" "cd ${PROJECT_DIR} && exec ${PYTHON} app.py --host ${HOST} --port ${PORT} >> ${LOG_FILE} 2>&1"
echo "[run.sh] 已在 tmux 会话 ${SESSION} 中启动 app.py（${HOST}:${PORT}），日志：${LOG_FILE}"

# 等待 Gradio 就绪
for i in $(seq 1 90); do
  code="$(curl -s -o /dev/null -w '%{http_code}' "http://${HOST}:${PORT}/" || true)"
  if [ "${code}" = "200" ]; then
    echo "[run.sh] Gradio 已就绪：http://${HOST}:${PORT}/ (HTTP ${code}, 等待 ${i}s)"
    exit 0
  fi
  sleep 1
done

echo "[run.sh] 等待超时（90s），请查看日志：${LOG_FILE}"
tail -n 40 "${LOG_FILE}" || true
exit 1
