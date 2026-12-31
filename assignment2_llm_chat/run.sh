#!/usr/bin/env bash
# =============================================================================
# 作业 2：本地部署大语言模型 + 聊天窗 —— 服务器端启动脚本
#
# 用法：
#   ./run.sh start    在 tmux 会话 a2 中后台启动 Gradio（默认）
#   ./run.sh stop     停止 tmux 会话 a2
#   ./run.sh restart  重启
#   ./run.sh status   查看进程 / 端口 / Ollama 状态
#   ./run.sh logs     查看应用日志（最后 80 行）
#   ./run.sh fg       前台直接运行（调试用，Ctrl+C 退出）
#
# 说明：
#   * Gradio 绑定 127.0.0.1:7860，仅通过 SSH 隧道访问：
#       ssh -N -L 11434:127.0.0.1:11434 -L 7860:127.0.0.1:7860 ubuntu@10.40.13.232
#     然后在本机浏览器打开 http://127.0.0.1:7860
#   * 依赖服务器上已运行的 Ollama（/data/deeplearning_hw/scripts/start_ollama.sh，GPU1）。
#     本脚本不会启动 / 重启 Ollama。
#   * 服务器 / 盘空间很小，缓存与临时文件统一放到 /data/deeplearning_hw 下。
# =============================================================================
set -uo pipefail

APP_DIR="/data/deeplearning_hw/projects/assignment2_llm_chat"
PY="/data/deeplearning_hw/venv/bin/python"
LOG_DIR="/data/deeplearning_hw/logs"
LOG_FILE="${LOG_DIR}/a2.log"
SESSION="a2"
HOST="127.0.0.1"
PORT="7860"
OLLAMA_URL="${OLLAMA_HOST:-http://127.0.0.1:11434}"
TMP_DIR="/data/deeplearning_hw/tmp"
CACHE_DIR="/data/deeplearning_hw/cache"

export OLLAMA_HOST="$OLLAMA_URL"
export GRADIO_SERVER_NAME="$HOST"
export GRADIO_SERVER_PORT="$PORT"
export GRADIO_ANALYTICS_ENABLED="False"
export GRADIO_TEMP_DIR="${TMP_DIR}/gradio"
export TMPDIR="$TMP_DIR"
export XDG_CACHE_HOME="$CACHE_DIR"
export PYTHONUNBUFFERED="1"
export PYTHONIOENCODING="utf-8"

prepare_dirs() {
    mkdir -p "$LOG_DIR" "$TMP_DIR/gradio" "$CACHE_DIR"
}

http_code() {
    curl -s -m 3 -o /dev/null -w "%{http_code}" "http://${HOST}:${PORT}/" 2>/dev/null || echo "000"
}

wait_ready() {
    local i code
    for i in $(seq 1 60); do
        code="$(http_code)"
        if [ "$code" = "200" ]; then
            return 0
        fi
        sleep 1
    done
    return 1
}

start_app() {
    prepare_dirs
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "[run.sh] tmux 会话 $SESSION 已存在（HTTP $(http_code)）。如需重启请执行：$0 restart"
        return 0
    fi
    if [ ! -f "$APP_DIR/app.py" ]; then
        echo "[run.sh] 找不到 $APP_DIR/app.py" >&2
        return 1
    fi
    echo "[run.sh] 启动 Gradio 聊天窗（tmux 会话 $SESSION，端口 $PORT）..."
    # 单引号包裹启动命令，由 tmux 内部的 shell 展开环境变量
    tmux new-session -d -s "$SESSION" \
        "cd '$APP_DIR' && OLLAMA_HOST='$OLLAMA_URL' GRADIO_SERVER_NAME='$HOST' GRADIO_SERVER_PORT='$PORT' \
GRADIO_ANALYTICS_ENABLED='False' GRADIO_TEMP_DIR='${TMP_DIR}/gradio' TMPDIR='$TMP_DIR' XDG_CACHE_HOME='$CACHE_DIR' \
PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 '$PY' app.py >> '$LOG_FILE' 2>&1"
    if wait_ready; then
        echo "[run.sh] ✅ 启动成功：http://${HOST}:${PORT}/ （HTTP 200），日志：$LOG_FILE"
    else
        echo "[run.sh] ❌ 启动超时（60s 内未返回 HTTP 200），请查看日志：$LOG_FILE" >&2
        tail -n 30 "$LOG_FILE" >&2 || true
        return 1
    fi
}

stop_app() {
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        tmux kill-session -t "$SESSION"
        echo "[run.sh] 已停止 tmux 会话 $SESSION"
    else
        echo "[run.sh] tmux 会话 $SESSION 不存在"
    fi
}

status_app() {
    echo "== tmux 会话 =="
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "会话 $SESSION：运行中"
        tmux list-panes -t "$SESSION" -F "  pane pid=#{pane_pid} cmd=#{pane_current_command}"
    else
        echo "会话 $SESSION：未运行"
    fi
    echo "== Gradio =="
    echo "HTTP http://${HOST}:${PORT}/ -> $(http_code)"
    echo "== Ollama =="
    curl -s -m 5 "http://127.0.0.1:11434/api/version" || echo "（Ollama 未响应）"
    echo
    curl -s -m 5 "http://127.0.0.1:11434/api/ps" || true
    echo
    echo "== 最近日志 =="
    tail -n 8 "$LOG_FILE" 2>/dev/null || echo "（暂无日志）"
}

fg_app() {
    prepare_dirs
    cd "$APP_DIR" || exit 1
    echo "[run.sh] 前台运行 app.py（Ctrl+C 退出），日志同时写入 $LOG_FILE"
    exec "$PY" app.py 2>&1 | tee -a "$LOG_FILE"
}

case "${1:-start}" in
    start)   start_app ;;
    stop)    stop_app ;;
    restart) stop_app; sleep 1; start_app ;;
    status)  status_app ;;
    logs)    tail -n 80 "$LOG_FILE" ;;
    fg)      fg_app ;;
    *)
        echo "用法：$0 [start|stop|restart|status|logs|fg]" >&2
        exit 1
        ;;
esac
