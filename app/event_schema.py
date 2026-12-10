# -*- coding: utf-8 -*-
"""事件规范字段补全：把各模块内部报告映射/补全成《四级预警交互与文案规范》§8 规范字段。

对齐依据：Prefall_四级预警交互与文案规范_V1.0 的 §8.1 必选字段（12 项）、§8.2 建议字段（9 项）、
§8.3 标准事件示例、§5 riskType 枚举表、§11 去重/升级/恢复规则、附录 B 等级锁定。

必选字段（12 项）：
    eventId / elderId / riskType / eventType / finalLevel / levelCode /
    status / titleKey / occurredAt / reasons / recommendedActions / source

建议字段（9 项）：score / confidence / baselineDeviation / trend / evidence /
    expiresAt / ackDeadline / copyVars / privacyFlags

等级枚举：GREEN=0 / YELLOW=1 / ORANGE=2 / RED=3（附录 B 锁定）
riskType 枚举：FALL / GAIT / BEHAVIOR / PSYCHOLOGICAL / ENVIRONMENT / DEVICE

本模块在报告落盘前统一补全规范字段（保留原内部字段，新增规范字段），
让端口 API 返回的 JSON 直接带齐规范字段，消除 App 端临时映射。
"""

from __future__ import annotations

import itertools
from datetime import datetime, timedelta
from typing import Any

# 默认守护对象 ID：单老人部署场景用固定值。
DEFAULT_ELDER_ID = "elder_001"

# 事件 ID 全局递增计数器（进程内保证唯一；格式对齐规范示例 evt_20260829_00031）
_event_counter = itertools.count(1)

# 各模块来源标识（source 字段，规范要求 {"module": ..., "version": ...}）
SOURCE_FALL_DETECT = {"module": "fall_detect", "version": "v1.0"}
SOURCE_GAIT = {"module": "gait", "version": "v1.0"}
SOURCE_ENV = {"module": "environment", "version": "v1.0"}
SOURCE_BEHAVIOR = {"module": "behavior", "version": "v1.0"}
SOURCE_PSYCHOLOGICAL = {"module": "psychological", "version": "v1.0"}
SOURCE_DEVICE = {"module": "device_monitor", "version": "v1.0"}

# 颜色级别 → levelCode
_LEVEL_CODE = {"GREEN": 0, "YELLOW": 1, "ORANGE": 2, "RED": 3}

# 风险等级（中文）→ 颜色级别
_RISK_LEVEL_TO_COLOR = {
    "基线收集中": "GREEN",
    "低风险": "GREEN",
    "关注": "YELLOW",
    "较高风险": "ORANGE",
    "高风险": "RED",
}

# 环境 home_safety risk_level（英文）→ 颜色级别
_ENV_LEVEL_TO_COLOR = {"low": "GREEN", "medium": "YELLOW", "high": "RED"}

# 各等级 ackDeadline（发生时间后多久未确认触发升级触达）；GREEN 不需要确认
_ACK_DEADLINE_SECONDS = {"YELLOW": 2 * 3600, "ORANGE": 30 * 60, "RED": 5 * 60}

# 事件默认时效（24 小时）
_EXPIRES_SECONDS = 24 * 3600


def elder_id_for(person_id: Any) -> str:
    """把 track_id / person_id 映射为守护对象 ID。

    单老人默认：None 或 0 → elder_001；多人：person_id=N → elder_{N+1:03d}。
    如上层已有更精确的老人 ID 映射，可在调用前用 report['elderId'] 覆盖。
    """
    if person_id is None:
        return DEFAULT_ELDER_ID
    try:
        pid = int(person_id)
    except (TypeError, ValueError):
        return DEFAULT_ELDER_ID
    if pid <= 0:
        return DEFAULT_ELDER_ID
    return f"elder_{pid + 1:03d}"


def _new_event_id() -> str:
    """生成全局唯一事件 ID：evt_YYYYMMDD_NNNNN（对齐规范示例）。"""
    n = next(_event_counter)
    return f"evt_{datetime.now().strftime('%Y%m%d')}_{n:05d}"


def _iso8601(ts: Any) -> str:
    """把 'YYYY-MM-DD HH:MM:SS' 或 'YYYY-MM-DD' 转成 ISO8601 'YYYY-MM-DDTHH:MM:SS+08:00'。"""
    if not ts:
        return ""
    s = str(ts)
    if " " in s and "T" not in s:
        s = s.replace(" ", "T")
    elif "T" not in s and len(s) == 10:  # 纯日期 YYYY-MM-DD
        s += "T00:00:00"
    if "T" in s and "+" not in s:
        s += "+08:00"
    return s


def _add_seconds_to_iso(iso: str, seconds: int) -> str:
    """给 ISO8601 时间加 N 秒，返回 ISO8601（保持 +08:00 时区）。"""
    if not iso:
        return ""
    try:
        dt = datetime.fromisoformat(iso.replace("+08:00", "+08:00"))
        return (dt + timedelta(seconds=seconds)).isoformat()
    except (ValueError, TypeError):
        return ""


def _enrich_common(
    report: dict[str, Any],
    *,
    event_id: str,
    risk_type: str,
    event_type: str,
    color: str,
    title_key: str,
    reasons: list[str],
    actions: list[str],
    source: dict[str, str],
) -> dict[str, Any]:
    """补全三模块共用的 12 项必选字段，返回「原字段 + 规范字段」合并后的 dict。"""
    ts = report.get("timestamp") or report.get("date") or ""
    out = dict(report)
    occurred_at = _iso8601(ts)
    out.update({
        "eventId": event_id,
        "elderId": report.get("elderId") or elder_id_for(report.get("person_id")),
        "riskType": risk_type,
        "eventType": event_type,
        "finalLevel": color,
        "levelCode": _LEVEL_CODE.get(color, 0),
        "status": "ACTIVE",
        "titleKey": title_key,
        "occurredAt": occurred_at,
        "reasons": list(reasons),
        "recommendedActions": list(actions),
        "source": dict(source),
    })
    # 建议字段：时效、确认截止、模板变量
    out["expiresAt"] = _add_seconds_to_iso(occurred_at, _EXPIRES_SECONDS)
    if color in _ACK_DEADLINE_SECONDS:
        out["ackDeadline"] = _add_seconds_to_iso(occurred_at, _ACK_DEADLINE_SECONDS[color])
    out["copyVars"] = {"elderId": out["elderId"], "eventType": event_type, "finalLevel": color}
    return out


def _fall_trend(report: dict[str, Any]) -> dict[str, Any] | None:
    """步态趋势：基于各指标相对基线的最大 z_score 判断方向与幅度。"""
    metrics = report.get("metrics")
    if not isinstance(metrics, list) or not metrics:
        return None
    best_z = 0.0
    best_key = ""
    for m in metrics:
        if not isinstance(m, dict):
            continue
        try:
            z = float(m.get("z_score") or 0.0)
        except (TypeError, ValueError):
            continue
        if abs(z) > abs(best_z):
            best_z = z
            best_key = str(m.get("key", ""))
    direction = "up" if best_z > 0 else ("down" if best_z < 0 else "stable")
    return {"direction": direction, "magnitude": round(abs(best_z), 3), "basis": best_key or None}


def enrich_alert(alert: dict[str, Any]) -> dict[str, Any]:
    """跌倒判断告警 → 规范事件字段（疑似跌倒，直接 RED「立即确认」链路）。"""
    out = _enrich_common(
        alert,
        event_id=alert.get("event_id") or _new_event_id(),
        risk_type="FALL",
        event_type="FALL_SUSPECTED",
        color="RED",
        title_key="fall.red.title",
        reasons=["检测到疑似跌倒，请立即确认老人是否安全"],
        actions=["CONTACT_ELDER", "VIEW_EVENT"],
        source=SOURCE_FALL_DETECT,
    )
    out.setdefault("confidence", alert.get("confidence"))
    out.setdefault("privacyFlags", {"snapshot": True, "clip": True})
    return out


def enrich_fall_risk(report: dict[str, Any]) -> dict[str, Any]:
    """跌倒预测（步态风险）→ 规范事件字段。"""
    risk_level = str(report.get("risk_level", ""))
    color = _RISK_LEVEL_TO_COLOR.get(risk_level, "GREEN")
    reasons = list(report.get("main_reasons", []))
    out = _enrich_common(
        report,
        event_id=_new_event_id(),
        risk_type="GAIT",
        event_type="GAIT_INSTABILITY",
        color=color,
        title_key=f"gait.{color.lower()}.title",
        reasons=reasons,
        actions=_risk_actions(color),
        source=SOURCE_GAIT,
    )
    out.setdefault("score", report.get("risk_score"))
    baseline_deviation = _max_metric_deviation(report)
    if baseline_deviation is not None:
        out["baselineDeviation"] = baseline_deviation
    trend = _fall_trend(report)
    if trend is not None:
        out["trend"] = trend
    evidence = _gait_evidence(report)
    if evidence:
        out["evidence"] = evidence
    return out


def enrich_environment(report: dict[str, Any]) -> dict[str, Any]:
    """环境检测 → 规范事件字段。"""
    home = report.get("home_safety") or {}
    quality = report.get("quality") or {}
    env_level = str(home.get("risk_level", "low"))
    color = _ENV_LEVEL_TO_COLOR.get(env_level, "GREEN")
    event_type = _env_event_type(quality, home)
    reasons = list(home.get("risk_items", []))
    # recommendedActions 用动作代码（建议文案保留在 home_safety.suggestions 原字段里）
    actions = _risk_actions(color)
    out = _enrich_common(
        report,
        event_id=_new_event_id(),
        risk_type="ENVIRONMENT",
        event_type=event_type,
        color=color,
        title_key=f"env.{color.lower()}.title",
        reasons=reasons,
        actions=actions,
        source=SOURCE_ENV,
    )
    out.setdefault("score", home.get("risk_score"))
    return out


def enrich_behavior(report: dict[str, Any]) -> dict[str, Any]:
    """生活行为（久坐/久静/活动节律）→ 规范事件字段。"""
    risk_level = str(report.get("risk_level", ""))
    color = _RISK_LEVEL_TO_COLOR.get(risk_level, "GREEN")
    reasons = list(report.get("anomalies", []))
    event_type = _behavior_event_type(report)
    out = _enrich_common(
        report,
        event_id=_new_event_id(),
        risk_type="BEHAVIOR",
        event_type=event_type,
        color=color,
        title_key=f"behavior.{color.lower()}.title",
        reasons=reasons,
        actions=_risk_actions(color),
        source=SOURCE_BEHAVIOR,
    )
    out.setdefault("score", report.get("risk_score"))
    return out


def enrich_psychological(report: dict[str, Any]) -> dict[str, Any]:
    """心理风险筛查 → 规范事件字段。"""
    color = _psych_color(report)
    reasons = []
    label_text = str(report.get("label_text", ""))
    if color in ("YELLOW", "ORANGE", "RED"):
        reasons.append(f"心理状态风险评估提示：{label_text}" if label_text else "心理状态风险需关注")
    out = _enrich_common(
        report,
        event_id=_new_event_id(),
        risk_type="PSYCHOLOGICAL",
        event_type="PSY_RISK_TREND",
        color=color,
        title_key=f"psych.{color.lower()}.title",
        reasons=reasons,
        actions=_risk_actions(color),
        source=SOURCE_PSYCHOLOGICAL,
    )
    score = report.get("score")
    if score is not None:
        out["score"] = score
    return out


def _risk_actions(color: str) -> list[str]:
    """按风险等级给建议动作代码。"""
    if color in ("ORANGE", "RED"):
        return ["CONTACT_ELDER", "VIEW_EVENT"]
    if color == "YELLOW":
        return ["VIEW_EVENT"]
    return []


def _max_metric_deviation(report: dict[str, Any]) -> float | None:
    """从 metrics 里取各指标相对基线的最大 |z_score|，作为 baselineDeviation。"""
    metrics = report.get("metrics")
    if not isinstance(metrics, list) or not metrics:
        return None
    best = None
    for m in metrics:
        if not isinstance(m, dict):
            continue
        try:
            abs_z = abs(float(m.get("z_score") or 0.0))
        except (TypeError, ValueError):
            continue
        if best is None or abs_z > best:
            best = abs_z
    return round(best, 3) if best is not None else None


def _gait_evidence(report: dict[str, Any]) -> dict[str, Any] | None:
    """从 raw_metrics 提取步态证据结构（次数/时长/幅度）。"""
    raw = report.get("raw_metrics")
    if not isinstance(raw, dict) or not raw:
        return None
    evidence: dict[str, Any] = {}
    mapping = {
        "stop_go_count": "走走停停次数",
        "center_sway_x": "左右晃动幅度",
        "cadence": "步频",
        "trunk_angle": "躯干倾斜角",
        "left_right_asymmetry": "左右不对称",
    }
    for key, name in mapping.items():
        if key in raw:
            evidence[name] = raw[key]
    return evidence or None


def _env_event_type(quality: dict[str, Any], home: dict[str, Any]) -> str:
    """按环境报告内容映射 eventType：暗→LOW_LIGHT，否则→OBSTACLE。"""
    issues = quality.get("issues") or []
    text = " ".join(str(i) for i in issues)
    if any(k in text for k in ("暗", "亮度", "光线", "曝光")):
        return "LOW_LIGHT"
    return "OBSTACLE"


def _behavior_event_type(report: dict[str, Any]) -> str:
    """按行为报告内容映射 eventType：久静/久坐/无人→PROLONGED_INACTIVITY，否则→ROUTINE_CHANGE。"""
    anomalies = " ".join(str(a) for a in report.get("anomalies", []))
    if any(k in anomalies for k in ("静止", "久坐", "无人", "躺卧", "不动")):
        return "PROLONGED_INACTIVITY"
    return "ROUTINE_CHANGE"


def _psych_color(report: dict[str, Any]) -> str:
    """心理风险分 → 颜色级别（心理模块阈值 0.40 为筛查线，本处按分数粗分）。"""
    try:
        score = float(report.get("score") or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    if score >= 0.80:
        return "ORANGE"
    if score >= 0.50:
        return "YELLOW"
    return "GREEN"


def enrich_device(report: dict[str, Any]) -> dict[str, Any]:
    """设备可用性（摄像头/流离线）→ 规范事件字段。

    DEVICE 是「监护能力下降」而非「老人风险变高」，按规范 §5 用 YELLOW（关注）级、
    不进入健康 DRI；恢复后 status 置为 RESOLVED、finalLevel 回 GREEN。
    """
    online = bool(report.get("online", False))
    color = "GREEN" if online else "YELLOW"
    reasons = ["视频流已恢复"] if online else ["视频流中断，摄像头可能离线"]
    out = _enrich_common(
        report,
        event_id=_new_event_id(),
        risk_type="DEVICE",
        event_type="STREAM_UNAVAILABLE",
        color=color,
        title_key=f"device.{color.lower()}.title",
        reasons=reasons,
        actions=["VIEW_EVENT"],
        source=SOURCE_DEVICE,
    )
    out["status"] = "RESOLVED" if online else "ACTIVE"
    return out
