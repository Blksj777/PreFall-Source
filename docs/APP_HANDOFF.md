# PreFall 对接说明（App 端）

> 本文档是 PreFall 服务端对外的最新对接说明，只讲「输入是什么、输出是什么、接口怎么调」，供 App 端对接使用。

## 一、整体说明

PreFall 是一条视频流进、三个模块出。三个模块各占一个端口，App 按需从对应端口取数据：

| 模块 | 端口 | 作用 | 输出时机 |
|---|---|---|---|
| 跌倒判断 | 3001 | 判断「是否已经发生跌倒」 | 检测到跌倒时产生告警 |
| 跌倒预测 | 3002 | 提示「近期跌倒风险是否升高」 | 持续评估，约每分钟更新 |
| 环境检测 | 3003 | 评估「画面可用性 + 居家环境风险」 | 手动触发后才出一份 |

## 二、输入（PreFall 需要什么）

PreFall 只需要一个「能持续观看的视频流地址」，通过环境变量 `PREFALL_VIDEO_SOURCE` 配置。支持 RTSP / RTMP / HTTP-FLV / 本地视频文件，例如：

```text
PREFALL_VIDEO_SOURCE=https://rtmp01open.ys7.com:9188/openlive/xxxx.hd.flv
```

视频流由摄像头/取流服务提供。PreFall 只消费这一个输入，不调用摄像头侧的其他接口。

## 三、模块一：跌倒判断（端口 3001）

### 接口

```text
GET /health                     # 健康检查
GET /latest                     # 最新一条告警
GET /history?limit=50           # 历史告警（倒序，最新在前）
GET /timeline?limit=20          # 时间轴事件（含"回看视频已就绪"通知）
GET /videos?limit=50            # 回看视频生成状态
```

### 告警输出字段（/latest 的 data 或 /history 的 items）

| 字段 | 类型 | 说明 |
|---|---|---|
| `event_id` | string | 告警事件唯一 ID，用于关联回看视频 |
| `timestamp` | string | 告警时间（`YYYY-MM-DD HH:MM:SS`） |
| `timestamp_sec` | float | 告警在视频流内的秒数 |
| `confidence` | float | 跌倒概率（触发时最高值） |
| `segment_start_sec` / `segment_end_sec` | float | 疑似跌倒区间 |
| `person_id` | int/null | 多人场景下区分是哪个人 |
| `snapshot` | string | 截图文件（服务器本地路径，下载见「六」） |
| `clip` | string | 回看视频文件（服务器本地路径） |
| `clip_status` | string | `recording`（生成中）/ `completed` / `failed` |
| `pre_clip_seconds` / `post_clip_seconds` | float | 回看视频前后时长 |

### 时间轴事件字段（/timeline）

| 字段 | 说明 |
|---|---|
| `event_id` | 事件 ID（形如 `tl_{告警ID}_video`） |
| `event_type` | 目前为 `fall_video_ready`（回看视频已生成） |
| `title` / `description` | 事件标题 / 描述 |
| `severity` | `critical` |
| `metadata.fall_event_id` | 关联的告警 `event_id` |
| `metadata.clip_status` | 视频生成状态 |

**App 重点**：告警触发那一刻，`clip_status` 还是 `recording`，回看视频约 10 秒后才写完。App 拿「视频已就绪」通知时，轮询 `/timeline`，找到 `metadata.fall_event_id` 等于某条告警 `event_id` 的事件，即表示该告警的回看视频已生成完毕。

## 四、模块二：跌倒预测（端口 3002）

### 接口

```text
GET /health
GET /latest                     # 最新一条风险评估
GET /history?limit=50           # 历史风险评估
```

### 输出字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `timestamp` | string | 评估时间 |
| `risk_score` | float | 最终风险分（0–100） |
| `risk_level` | string | 风险等级（见下表） |
| `gait_score` | float | 步态分（0–100） |
| `baseline_status` | string | `collecting`（基线收集中）/ `ready` |
| `baseline_windows` | int | 已积累的基线窗口数 |
| `quality` | object | 画面可用性（`usable`、`issues`、人体检测比例等） |
| `main_reasons` | list | 前 5 条风险原因（中文可读） |
| `metrics` | list | 10 项步态指标明细（每项含 `key`/`name`/`value`/`unit`/`baseline_mean`/`z_score`/`risk_level`） |
| `raw_metrics` | object | 原始指标值 |
| `risk_modifiers` | list | 修正项（`DRI 风险指数`、`近期跌倒史`） |

### 风险等级

| `risk_score` | `risk_level` |
|---|---|
| 基线未建立 | 基线收集中 |
| < 30 | 低风险 |
| 30 ~ 55 | 关注 |
| 55 ~ 75 | 较高风险 |
| ≥ 75 | 高风险 |

**App 重点**：跌倒预测不是插电就出分的——需要老人先在画面中正常活动一段时间（约 10~20 分钟）建立个人步态基线，此前 `baseline_status` 为 `collecting`、`risk_level` 为「基线收集中」。这是「越用越准」的设计，不是异常。

## 五、模块三：环境检测（端口 3003）

环境检测为**按需触发**：默认不自动检测，App 调用触发接口后，采样 20 帧才出一份报告。

### 接口

```text
GET  /health
POST /trigger                    # 触发一次环境检测（采样 20 帧出报告）
GET  /latest                     # 最新一份环境报告
GET  /history?limit=50           # 历史环境报告
```

### 输出字段

```json
{
  "timestamp": "2026-08-29 15:00:00",
  "quality": {
    "status": "good",                 // good / warning / bad
    "status_text": "适合检测",          // 适合检测 / 勉强可用 / 不适合检测
    "quality_score": 92,               // 0-100
    "can_run_fall_detection": true,    // 是否建议继续跑跌倒检测
    "issues": ["画面偏暗"],
    "suggestions": ["增加房间光照"]
  },
  "home_safety": {
    "risk_level": "medium",            // low / medium / high
    "risk_level_text": "中风险",        // 低风险 / 中风险 / 高风险
    "risk_score": 30,                  // 0-100
    "can_assess": true,
    "risk_items": ["地面或下半画面检测到较多可见物体：行李箱"],
    "suggestions": ["建议人工复核画面中的风险线索"]
  }
}
```

### 等级划分

环境质量（`quality.status`）：

| 状态 | 含义 |
|---|---|
| `good` | 适合检测 |
| `warning` | 勉强可用 |
| `bad` | 不适合检测 |

居家风险（`home_safety`）：

| `risk_score` | `risk_level_text` |
|---|---|
| < 30 | 低风险 |
| 30 ~ 60 | 中风险 |
| ≥ 60 | 高风险 |

**App 重点**：环境检测输出的是「风险线索 + 建议」，聚焦画面可用性、光线、通道障碍物、老人附近风险物、家具边角五类发现，供环境安全卡片展示。

## 六、媒体文件下载（截图 / 回看视频）

告警里的 `snapshot`（截图 jpg）和 `clip`（回看视频 mp4）返回的是**服务器上的完整本地路径**，不能直接当链接用。App 需按下面规则拼成下载地址：

1. 取路径最后一段作为文件名；
2. 拼到跌倒判断端口下：`http://服务器IP:3001/events/{文件名}`。

示例：

```text
告警返回 snapshot = "/root/prefall-app/Prefall_System/events/fall-xxx.jpg"
App 下载截图 → http://服务器IP:3001/events/fall-xxx.jpg
```

## 七、接口返回的统一结构

- `/latest`：`{"module": "...", "kind": "...", "data": { ... }}`
- `/history`、`/timeline`、`/videos`：`{"module": "...", "kind": "...", "items": [ ... ]}`
- `/health`：`{"ok": true, "module": "...", "kind": "..."}`

## 八、给 App 对接的几点提醒

1. **三个端口都要在服务器安全组放行**（3001 / 3002 / 3003，TCP），否则外网连不上。
2. **跌倒判断是实时告警**（紧急），**跌倒预测是风险趋势**（非紧急），**环境检测是按需报告**，三者用途不同。
3. **回看视频是异步的**：用 `/timeline` 轮询拿「视频已就绪」通知。
4. **跌倒预测有预热期**：基线建立前显示「基线收集中」，属正常。
