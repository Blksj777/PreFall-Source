# PreFall 部署镜像：Ubuntu 22.04 + Python 3.10 + CPU torch
# 用途：在 CentOS 7 等老系统服务器上，用 Docker 跑一个干净的运行环境
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

# 基础工具 + Python + ffmpeg（音频拆轨备用）
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 先装依赖（利用 Docker 分层缓存，代码改动不必重装）
# 关键：torch 必须装 CPU 版；ultralytics 用 --no-deps 避免拉错 opencv
RUN pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip3 install ultralytics --no-deps \
    && pip3 install opencv-python-headless numpy pandas lapx nvidia-ml-py

# 复制代码 + 模型
COPY run_service.py .
COPY app ./app
COPY scripts/features/export_yolo_pose_features.py ./scripts/features/
COPY models ./models
COPY start.sh ./start.sh
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

# 三个门端口
EXPOSE 3001 3002 3003

# 启动：一个分析进程 + 三个门进程
CMD ["/app/start.sh"]
