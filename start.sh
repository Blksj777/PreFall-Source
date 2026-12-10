#!/bin/bash
# PreFall 容器启动脚本：1 个分析进程 + 3 个门进程
set -e

# 视频源从环境变量读；不在代码里写死真实摄像头地址。
SOURCE="${PREFALL_VIDEO_SOURCE:-${STREAM_URL:-${RTSP_URL:-${RTMP_URL:-${VIDEO_SOURCE:-}}}}}"
if [ -z "$SOURCE" ]; then
    echo "[启动失败] 缺少视频源，请设置 PREFALL_VIDEO_SOURCE / STREAM_URL / RTSP_URL / RTMP_URL / VIDEO_SOURCE"
    exit 1
fi
export PREFALL_VIDEO_SOURCE="$SOURCE"

# 服务器上优先使用已安装依赖的 conda Python；也可用 PYTHON_BIN 覆盖。
PY="${PYTHON_BIN:-/root/miniconda3/envs/prefall/bin/python}"
if [ ! -x "$PY" ]; then
    PY="$(command -v python3)"
fi

echo "[启动] 分析进程（跌倒判断 + 跌倒预测 + 环境检测）"
"$PY" run_service.py --no-mental --device cpu --yolo-device cpu --report-port 0 &
ANALYZER=$!

echo "[启动] 门 3001 = 跌倒判断"
"$PY" app/report_server.py --port 3001 --module fall-detect &

echo "[启动] 门 3002 = 跌倒预测"
"$PY" app/report_server.py --port 3002 --module fall-risk &

echo "[启动] 门 3003 = 环境检测"
"$PY" app/report_server.py --port 3003 --module environment &

echo "[就绪] 三个门已打开，等待数据..."
wait "$ANALYZER"
