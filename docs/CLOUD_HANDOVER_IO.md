# PreFall 云服务器交接输入输出

当前对外只交接三个模块：

1. 跌倒判断
2. 跌倒预测
3. 环境检测

DRI 八维放在“跌倒预测”内部做辅助信息。心理模块不单独作为主判断依据，主要作为用户可读心理辅助报告。

## 1. 云服务器启动方式

### 方式 A：命令行传输入

```bash
python run_service.py --source "<视频流地址>" --report-port 3001
```

### 方式 B：环境变量传输入

```bash
export PREFALL_VIDEO_SOURCE="<视频流地址>"
export PREFALL_REPORT_PORT=3001
python run_service.py
```

Windows PowerShell：

```powershell
$env:PREFALL_VIDEO_SOURCE="<视频流地址>"
$env:PREFALL_REPORT_PORT="3001"
python run_service.py
```

启动后访问：

```text
http://服务器IP:3001
```

接口统一在同一个端口下，但按模块拆分。

## 2. 环境变量

| 环境变量 | 是否必需 | 说明 |
|---|---|---|
| `PREFALL_VIDEO_SOURCE` | 是 | 视频流地址，支持 RTSP/RTMP/HTTP 或本地视频路径 |
| `PREFALL_AUDIO_SOURCE` | 否 | 独立音频流地址；没有则尝试用视频源自带音频 |
| `PREFALL_REPORT_PORT` | 否 | API/报告端口，默认 `8000`；可改为 `3001/3002/3003` |
| `PREFALL_FALL_THRESHOLD` | 否 | 跌倒判断阈值，默认 `0.85` |
| `PREFALL_DEVICE` | 否 | `auto` / `cpu` / `cuda`，默认 `auto` |
| `PREFALL_YOLO_DEVICE` | 否 | YOLO 推理设备，不填则跟随 `PREFALL_DEVICE` |
| `PREFALL_NO_MENTAL` | 否 | `1/true` 表示禁用心理辅助模块 |
| `PREFALL_MAX_FRAMES` | 否 | 调试用最大处理帧数，生产保持 `0` 或不填 |

兼容别人的变量名：

```text
VIDEO_SOURCE / CAMERA_SOURCE / STREAM_URL / RTSP_URL / RTMP_URL
REPORT_PORT / PORT
AUDIO_SOURCE / AUDIO_STREAM_URL
```

如果对方已经定好了变量名，优先让他们把视频流地址映射到 `PREFALL_VIDEO_SOURCE` 或 `STREAM_URL`。

## 3. 三个模块接口

### 跌倒判断模块

最新结果：

```text
GET /api/modules/fall-detect/latest
```

历史结果：

```text
GET /api/modules/fall-detect/history?limit=50
```

回看视频就绪通知（时间轴事件）：

```text
GET /api/modules/fall-detect/timeline?limit=20
```

回看视频生成状态：

```text
GET /api/modules/fall-detect/videos?limit=50
```

（三端口部署时，上述接口在跌倒判断端口 3001 上等价为 `/latest`、`/history`、`/timeline`、`/videos`）

输出示例：

```json
{
  "module": "fall-detect",
  "kind": "alert",
  "data": {
    "timestamp": "2026-08-25 12:00:00",
    "timestamp_sec": 8.9,
    "confidence": 0.979,
    "segment_start_sec": 7.8,
    "segment_end_sec": 8.9,
    "snapshot": "events/fall-xxx.jpg",
    "clip": "events/fall-xxx.mp4",
    "person_id": 3
  }
}
```

用途：App 强提醒、告警详情、误报/已处理状态流转。

**截图/回看视频下载规则**：告警里的 `snapshot`（jpg）和 `clip`（mp4）返回的是服务器完整本地路径（如 `/root/prefall-app/Prefall_System/events/fall-xxx.jpg`），App 需取文件名拼成 `http://服务器IP:3001/events/{文件名}` 下载。

**回看视频是异步的**：告警触发时 `clip_status` 还是 `"recording"`，约 10 秒后才写完。App 用 `GET /api/modules/fall-detect/timeline?limit=20` 轮询，找 `event_type == "fall_video_ready"` 且 `metadata.fall_event_id` 与告警 `event_id` 对应的事件，即表示视频已就绪。

### 跌倒预测模块

最新结果：

```text
GET /api/modules/fall-risk/latest
```

历史结果：

```text
GET /api/modules/fall-risk/history?limit=50
```

输出示例：

```json
{
  "module": "fall-risk",
  "kind": "fall_risk",
  "data": {
    "risk_score": 55.1,
    "risk_level": "较高风险",
    "gait_score": 44.5,
    "baseline_status": "ready",
    "main_reasons": [
      "身体左右晃动高于个人平时范围（明显异常）",
      "躯干倾斜角高于个人平时范围（明显异常）"
    ],
    "dri_assist": {
      "dri_score": 36.5,
      "level_name": "关注",
      "active_dimensions": 7,
      "total_dimensions": 8
    },
    "psychological_report": {
      "summary": "近期情绪状态略有波动，建议家属多留意。"
    }
  }
}
```

用途：App 风险趋势、关怀提醒、非紧急风险提示。

注意：这是比赛原型的辅助风险预测，不宣称已完成真实家庭验证。

### 环境检测模块

> 环境检测为「按需触发」：默认不自动检测，需调用触发接口后才采样出一份报告。

触发检测：

```text
POST /api/modules/environment/trigger
```

（三端口部署时，环境检测端口 3003 上也可直接 `POST /trigger`）

最新结果：

```text
GET /api/modules/environment/latest
```

历史结果：

```text
GET /api/modules/environment/history?limit=50
```

输出示例：

```json
{
  "module": "environment",
  "kind": "environment",
  "data": {
    "quality": {
      "quality_score": 92,
      "status_text": "适合检测",
      "can_run_fall_detection": true
    },
    "home_safety": {
      "risk_score": 30,
      "risk_level_text": "中风险",
      "risk_items": [
        "地面或下半画面检测到较多可见物体：行李箱"
      ],
      "suggestions": [
        "建议人工复核画面中的风险线索"
      ]
    }
  }
}
```

用途：App 环境安全卡片、环境报告页。

注意：只能表述为风险线索/辅助建议，不能说成可靠识别所有危险源。

## 4. 旧兼容接口

```text
GET /api/reports?kind=alert&limit=50
GET /api/reports?kind=fall_risk&limit=50
GET /api/reports?kind=environment&limit=50
```

## 5. 我方交付给对方的内容

- 代码包
- 模型文件
- `requirements.txt`
- 启动方式和环境变量说明
- 三模块输入输出说明
- mock 数据生成脚本：`scripts/docs_tools/seed_app_api_mock_data.py`
- 三模块接口契约：`docs/THREE_MODULE_API_CONTRACT.md`

## 6. 对方需要给我的内容

- 云服务器地址和登录方式
- Python/CUDA 环境是否已准备好
- 视频流地址对应的环境变量名
- 希望使用的端口
- App/后端最终要轮询哪个接口
- 图片/视频片段是否需要转成对象存储 URL
- 告警确认/误报处理是否需要回写接口
