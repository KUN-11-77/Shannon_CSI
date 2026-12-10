#!/usr/bin/env bash
# One-command blind test for the teacher SVM + temporal fusion.
# Usage: ./run_demo.sh [serial-port]
set -euo pipefail
PORT="${1:-/dev/cu.usbmodem11301}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$ROOT/results/live_20261210/blind_$(date +%Y%m%d_%H%M%S).csv"
PHASES="${PHASES:-empty:60,walk:60,sit:60,empty:60}"

if [[ ! -e "$PORT" ]]; then
  echo "串口不存在: $PORT" >&2
  echo "可用串口:" >&2
  ls /dev/cu.* 2>/dev/null >&2 || true
  exit 2
fi

# 后台采集脚本会占用串口，测试前先停掉；测完会打印重启命令。
if pgrep -f "src/live_capture.py" >/dev/null 2>&1; then
  echo "检测到后台采集，先停止 live_capture.py ..."
  pkill -f "src/live_capture.py" 2>/dev/null || true
  sleep 2
fi

echo "串口: $PORT"
echo "输出: $OUT"
echo "协议: $PHASES"
echo "阶段之间自动留 3s 过渡，不记分。"
echo

cd "$ROOT"
python3 src/live_blind_test.py \
  --port "$PORT" \
  --phases "$PHASES" \
  --output "$OUT"

echo
echo "CSV 已保存: $OUT"
echo
echo "如需恢复后台采集，运行："
echo "nohup python3 src/live_capture.py --port $PORT --out-dir results/live_20261210/raw --rotate-seconds 300 > results/live_20261210/capture.log 2>&1 &"
