# PreFall

PreFall 从连续视频中提取人体姿态，识别疑似跌倒事件，并根据个人历史步态评估风险。步态风险评分描述当前特征相对于历史基线的变化。

服务入口为 run_service.py，模块接口见 [接口文档](docs/THREE_MODULE_API_CONTRACT.md)。部署前，将配套模型目录 models/ 放在仓库根目录，并通过环境变量 PREFALL_VIDEO_SOURCE 提供视频源。部署步骤见 [部署说明](docs/CLOUD_HANDOVER_IO.md)。
