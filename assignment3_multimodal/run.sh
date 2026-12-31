#!/usr/bin/env bash
# 作业3：多模态大模型应用启动脚本（服务器 10.40.13.232）
# 用法： ./run.sh [start|stop|restart|status|logs|fg]
set -u
APP_DIR="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-/data/deeplearning_hw/venv/bin/python}"
HOST="${GRADIO_SERVER_NAME:-127.0.0.1}"
PORT="${GRADIO_SERVER_PORT:-7861}"
SESSION="a3"
LOG_DIR="/data/deeplearning_hw/logs"
LOG_FILE="$LOG_DIR/a3.log"
mkdir -p "$LOG_DIR"

start_app() {
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "tmux 会话 $SESSION 已在运行"; return 0
    fi
    tmux new-session -d -s "$SESSION" \
        "cd '$APP_DIR' && GRADIO_SERVER_NAME='$HOST' GRADIO_SERVER_PORT='$PORT' '$PY' app.py >> '$LOG_FILE' 2>&1"
    sleep 4
    echo "[ok] 已在 tmux 会话 $SESSION 启动：http://$HOST:$PORT"
}

stop_app() {
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        tmux kill-session -t "$SESSION" && echo "[ok] 已停止会话 $SESSION"
    else
        echo "[info] 会话 $SESSION 未运行"
    fi
    pkill -f "assignment3_multimodal/app.py" 2>/dev/null || true
}

case "${1:-start}" in
    start)   start_app ;;
    stop)    stop_app ;;
    restart) stop_app; sleep 1; start_app ;;
    status)
        tmux ls 2>/dev/null | grep -E "^${SESSION}:" || echo "会话 $SESSION 未运行"
        code=$(curl -s -o /dev/null -m 5 -w "%{http_code}" "http://$HOST:$PORT/" || true)
        echo "HTTP http://$HOST:$PORT/ -> ${code:-000}"
        ;;
    logs)    tail -n 80 "$LOG_FILE" 2>/dev/null || true ;;
    fg)
        cd "$APP_DIR" || exit 1
        exec "$PY" app.py 2>&1 | tee -a "$LOG_FILE"
        ;;
    *) echo "用法：$0 [start|stop|restart|status|logs|fg]" >&2; exit 1 ;;
esac
