# PreFall · 视频跌倒监测与步态评估

PreFall 从同一段视频中提取人体姿态，同时回答两个问题：画面中是否出现疑似跌倒？同一跟踪对象近期的步态与自己的历史记录相比，有哪些变化？前者生成事件记录，后者给出步态偏离评分及其依据。评分需要有效观测和个人基线，不能解释为未来跌倒的概率。

## 运行前准备

本仓库提供 Python 源码和接口文档。完整视频推理需要配套权重。项目训练的跌倒分类器目前没有随仓库发布；如需复现实验，可通过仓库 Issues 询问其获取方式。准备好以下文件后再启动：

    models/
      yolo26x-pose.pt
      yolo26s.pt
      fall_lstm/
        fall_lstm_best.pt
        feature_mean.npy
        feature_std.npy

姿态模型提取关键点，目标检测模型用于环境分析。分类器使用与训练时一致的特征顺序和标准化统计值。若检查点已包含均值与标准差，程序会直接读取其中的统计值。

## 用一段本地视频开始

以下命令在 Windows PowerShell 中执行，使用 CPU 和本地视频文件。请先安装 Python 和 Git，并在运行前把自己的视频路径填入最后一行。

~~~powershell
git clone https://github.com/Blksj777/PreFall-Source.git
cd PreFall-Source
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_service.py --source "C:\Videos\walk.mp4" --device cpu --yolo-device cpu --no-mental --no-speech-interaction --report-port 0
~~~

此示例只写本地文件。处理结束后打开 `data/reports/` 查看生成的 JSONL 报告，每行是一条记录。满足跌倒事件确认条件时，截图和回看片段写入 `events/`。短视频可能只产生“基线收集中”或窗口质量不足的结果，解释分数时请同时查看质量及基线状态。

## 代码入口

- [服务入口](run_service.py) 接收本地文件或视频流，运行姿态分析。
- [步态评估](app/fall_risk_predictor.py) 从时间窗口提取步态指标，并与个人历史基线比较。
- [三模块接口](docs/THREE_MODULE_API_CONTRACT.md) 定义事件、风险和环境结果。[部署说明](docs/CLOUD_HANDOVER_IO.md) 列出视频源配置和查询方法。
