# PreFall 三模块接口契约

当前对外只保留三个模块：

1. 跌倒判断模块：判断是否已经发生疑似跌倒。
2. 跌倒预测模块：基于步频/步态为主，结合 DRI 八维辅助信息，提示近期跌倒风险是否上升。
3. 环境检测模块：判断画面可用性和居家环境风险线索。

说明：DRI 八维不作为单独对外模块，放在跌倒预测模块内部作为辅助信息。心理模块不作为主判断依据，主要形成用户可读的心理辅助报告，少量作为 DRI 弱信号。

## 1. 跌倒判断模块

### 输入

```json
{
  "source": "rtsp://... 或本地视频路径",
  "person_id": "可选，多人场景由系统生成",
  "threshold": 0.85,
  "confirm_seconds": 1.0
}
```

### 输出

```json
{
  "module": "fall_detect",
  "timestamp": "2026-08-27 15:00:00",
  "has_fall": true,
  "confidence": 0.979,
  "risk_level": "critical",
  "person_id": 3,
  "segment_start_sec": 7.8,
  "segment_end_sec": 8.9,
  "snapshot": "events/fall-xxx.jpg",
  "clip": "events/fall-xxx.mp4",
  "status": "pending"
}
```

### App 重点

- 用于强提醒和告警处理。
- 需要支持“确认 / 误报 / 已处理”的状态回写。
- 这是事件检测，不等于长期风险预测。

## 2. 跌倒预测模块

### 输入

```json
{
  "source": "rtsp://... 或本地视频路径",
  "person_id": 3,
  "window_seconds": 60,
  "use_dri": true,
  "include_psychological_report": true
}
```

### 输出

```json
{
  "module": "fall_risk",
  "timestamp": "2026-08-27 15:05:00",
  "person_id": 3,
  "risk_score": 55.1,
  "risk_level": "较高风险",
  "gait_score": 44.5,
  "baseline_status": "ready",
  "main_reasons": [
    "身体左右晃动高于个人平时范围（明显异常）",
    "躯干倾斜角高于个人平时范围（明显异常）"
  ],
  "gait_metrics": {
    "cadence": 0.72,
    "cadence_variability": 0.31,
    "center_sway_x": 0.052,
    "trunk_angle": 25.0,
    "knee_angle_range": 8.4
  },
  "dri_assist": {
    "dri_score": 36.5,
    "level_name": "关注",
    "active_dimensions": 7,
    "total_dimensions": 8
  },
  "psychological_report": {
    "enabled": true,
    "summary": "近期情绪状态略有波动，建议家属多留意。",
    "risk_level": "关注",
    "score": 0.497
  },
  "risk_modifiers": [
    {
      "key": "recent_fall_events",
      "name": "近期跌倒史",
      "score_boost": 20.0
    }
  ],
  "quality": {
    "usable": true,
    "issues": []
  }
}
```

### App 重点

- 用于“风险趋势/关怀提醒”，不用于紧急告警。
- 展示重点是原因：步频下降、步态晃动、姿态偏离、近期跌倒史。
- 心理结果只作为辅助报告展示，不能写成诊断。

## 3. 环境检测模块

> 环境检测为「按需触发」：默认不自动检测，App 调用触发接口后才采样 20 帧出一份环境报告。

### 触发方式

```text
POST /api/modules/environment/trigger
```

（三端口部署时，环境检测端口 3003 上也可直接 `POST /trigger`）

### 输出

```json
{
  "module": "environment",
  "timestamp": "2026-08-27 15:10:00",
  "quality": {
    "quality_score": 92,
    "status_text": "适合检测",
    "can_run_fall_detection": true
  },
  "home_safety": {
    "risk_score": 30,
    "risk_level_text": "中风险",
    "findings": [
      {
        "name": "通道障碍物",
        "result": "发现下半画面存在可见物体线索"
      },
      {
        "name": "家具边角",
        "result": "未发现明显硬边角线索"
      }
    ],
    "suggestions": [
      "建议人工复核画面中的风险线索"
    ]
  },
  "scene_image": "data/environment_reports/assets/example_scene.jpg"
}
```

### App 重点

- 用于环境安全建议，不作为跌倒告警。
- 表述必须是“风险线索/辅助建议”，不能说成可靠识别所有危险源。
- 当前用户版报告固定五项：画面可用性、光线、通道障碍物、老人附近风险物、家具边角。

## 当前 API

比赛 MVP 阶段提供只读接口（读取最近报告）+ 环境检测触发接口：

```text
GET /api/modules/fall-detect/latest
GET /api/modules/fall-detect/history?limit=50
GET /api/modules/fall-detect/timeline?limit=50   # 时间轴事件（含"回看视频已就绪"通知）
GET /api/modules/fall-detect/videos?limit=50     # 回看视频生成状态

GET /api/modules/fall-risk/latest
GET /api/modules/fall-risk/history?limit=50

GET /api/modules/environment/latest
GET /api/modules/environment/history?limit=50

POST /api/modules/environment/trigger   # 环境检测手动触发（不调用则不出报告）
```

三端口部署时，顶层接口等价于单模块（fall-detect 在 3001、fall-risk 在 3002、environment 在 3003）：

```text
GET http://服务器IP:3001/latest      # 同 /api/modules/fall-detect/latest
GET http://服务器IP:3001/history     # 同 /api/modules/fall-detect/history
GET http://服务器IP:3001/timeline    # 同 /api/modules/fall-detect/timeline
GET http://服务器IP:3001/videos      # 同 /api/modules/fall-detect/videos
POST http://服务器IP:3003/trigger    # 同 /api/modules/environment/trigger
```

兼容旧接口：

```text
GET /api/reports?kind=alert
GET /api/reports?kind=fall_risk
GET /api/reports?kind=environment
```

## 媒体文件下载（截图 / 回看视频）

跌倒告警里的 `snapshot`（截图，jpg）和 `clip`（回看视频，mp4）字段，实际返回的是**服务器上的完整本地路径**（例如 `/root/prefall-app/Prefall_System/events/fall-20260828-xxxx.jpg`），不是可直接访问的 URL。App 端需按下面规则拼成下载地址：

1. 取路径最后一段作为文件名（`fall-20260828-xxxx.jpg`）；
2. 拼到跌倒判断模块端口下：`http://服务器IP:3001/events/{文件名}`。

示例：

```
告警返回 snapshot = "/root/prefall-app/Prefall_System/events/fall-xxx.jpg"
App 下载截图 → http://服务器IP:3001/events/fall-xxx.jpg
clip（.mp4）同理 → http://服务器IP:3001/events/fall-xxx.mp4
```

**回看视频是异步生成的**：告警触发那一刻 `clip_status` 还是 `"recording"`，约 10 秒后才写完视频并落盘 `alert_video.jsonl` / `timeline.jsonl`。App 要拿「视频已就绪」通知，应轮询：

```text
GET /api/modules/fall-detect/timeline?limit=20
（三端口部署时：GET http://服务器IP:3001/timeline?limit=20）
```

找到 `event_type == "fall_video_ready"` 且 `metadata.fall_event_id` 与告警 `event_id` 对应的事件，即表示该次告警的回看视频已生成完毕。

后续正式接 App 时，再按这三个模块补状态回写、分页、权限和对象存储链接。
