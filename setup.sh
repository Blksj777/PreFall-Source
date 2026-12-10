#!/bin/bash
# PreFall 服务器端一键部署脚本（CentOS 7 + Docker）
# 用法：把部署包解压后，在解压目录里执行  bash setup.sh

set -e

echo "==> [1/4] 检查 Docker"
if ! command -v docker >/dev/null 2>&1; then
    echo "    Docker 未安装，开始安装（需要几分钟）..."
    sudo yum install -y yum-utils
    sudo yum-config-manager --add-repo https://download.docker.com/linux/centos/docker-ce.repo
    sudo yum install -y docker-ce docker-ce-cli containerd.io
    sudo systemctl start docker
    sudo systemctl enable docker
    echo "    Docker 安装完成"
else
    echo "    Docker 已安装，跳过"
fi

echo "==> [2/4] 构建镜像（第一次要下载依赖，约 5~15 分钟，请耐心等）"
sudo docker build -t prefall .

echo "==> [3/4] 启动容器"
if [ ! -f .env ]; then
    echo "    缺少 .env 文件！请先把摄像头视频源填进 .env（参考 .env.example），再重新运行本脚本"
    exit 1
fi
sudo docker rm -f prefall >/dev/null 2>&1 || true
sudo docker run -d --name prefall \
    --restart unless-stopped \
    --env-file .env \
    -p 3001:3001 -p 3002:3002 -p 3003:3003 \
    -v "$PWD/data:/app/data" \
    prefall

echo "==> [4/4] 完成！三个门已打开："
echo "    3001 = 跌倒判断    http://服务器IP:3001/latest"
echo "    3002 = 跌倒预测    http://服务器IP:3002/latest"
echo "    3003 = 环境检测    http://服务器IP:3003/latest"
echo ""
echo "查看日志：sudo docker logs -f prefall"
