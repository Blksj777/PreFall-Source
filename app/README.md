# 最终应用目录

这里放项目最终要运行的应用代码。训练、数据集处理、特征提取等实验脚本不放在这里。

当前入口：

```text
main.py
environment_monitor.py
home_safety_monitor.py
```

用途：第一版规则型跌倒检测和告警闭环，包括摄像头/视频输入、YOLO Pose、规则判断、本地报警、截图、事件视频片段和事件日志。

运行：

```powershell
python app/main.py --source 0
```

根目录的 `main.py` 只是兼容旧命令的转发入口。

`environment_monitor.py` 是环境报告检测模块，用于判断摄像头画面是否适合跌倒检测。当前通过 `scripts/inference/run_environment_report.py` 独立运行测试，后续再接入主程序。

`home_safety_monitor.py` 是居家环境风险提示模块，用于从画面中提示可能影响老人行走安全的风险线索。当前通过 `scripts/inference/run_home_safety_report.py` 独立运行测试。
