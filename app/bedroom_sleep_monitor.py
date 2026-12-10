# -*- coding: utf-8 -*-
"""卧室睡眠监测（轻量模块）：判断「是否在睡觉」，输出睡眠时长 / 起夜次数 / 睡眠碎片化。

定位：DRI 八维里 sleep_fragmentation（睡眠碎片化，events/h）维度的数据源，卧室摄像头专用。
轻量：不加载跌倒 LSTM / 步态 / 环境检测，只做「找床 + 躺卧 + 静止」的状态机推断。

输入：与 BehaviorMonitor 同构的「每帧轻量检测信息」，由调用方喂入，便于离线单元测试，
也便于未来接第二路卧室 RTSP 流时由 FallAlertService 的卧室线程逐帧喂。
床区 bed_region 由调用方用 yolo26s 检测 bed 类别（COCO 80 类含 bed）后传入。

睡眠状态机：
    awake_out ──躺卧+在床──▶ in_bed_awake ──连续静止≥asleep_static_seconds──▶ asleep
       ▲                                                                      │
       └────────── 离床≥arousal_min_away_seconds 记一次「起夜」 ◀──────────────┘

判定依据（行为近似，非医学睡眠分期）：
    - 在床上：人框中心落在床区 bbox 内 且 躺卧（宽高比 > lie_ratio_threshold）
    - 入睡：躺卧 + 连续静止超过阈值（默认 15 分钟）
    - 起夜：睡着后离床超过阈值（默认 5 分钟），每发生一次 arousal+1
    - sleep_fragmentation = 起夜次数 / 睡眠小时数（events/h）

已知局限：单摄像头无法区分「睡着」与「醒着但躺床不动」，只能把「躺卧+静止」近似为睡眠；
对 DRI 的碎片化趋势（主要看起夜次数）够用，不作为临床睡眠分期。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

# 躺卧判定：人体框宽高比大于该值视为横躺（与 fall_alert_service.LIE_RATIO_THRESHOLD 一致）
LIE_RATIO_THRESHOLD = 1.4
# 静止判定：人框中心移动（归一化坐标）小于该值视为静止
STILL_MOVE_THRESHOLD = 0.01


@dataclass
class SleepConfig:
    """睡眠监测配置。"""

    lie_ratio_threshold: float = LIE_RATIO_THRESHOLD  # 躺卧宽高比阈值
    asleep_static_seconds: float = 900.0  # 躺卧+静止多久算睡着（15 分钟）
    arousal_min_away_seconds: float = 300.0  # 离床多久算一次起夜（5 分钟）
    still_move_threshold: float = STILL_MOVE_THRESHOLD  # 人框中心移动阈值（归一化坐标）


class BedroomSleepMonitor:
    """卧室睡眠状态机。"""

    def __init__(self, config: SleepConfig | None = None) -> None:
        self.config = config or SleepConfig()
        self._state = "awake_out"  # awake_out / in_bed_awake / asleep
        self._bed_region: tuple[float, float, float, float] | None = None
        self._last_center: tuple[float, float] | None = None
        self._last_ts: float | None = None
        self._still_run = 0.0  # 当前连续静止（秒）
        self._away_run = 0.0  # 当前连续离床（秒）
        # 日累计
        self._sleep_sec = 0.0  # 当天睡眠总时长（秒）
        self._arousals = 0  # 当天起夜/觉醒次数
        self._sleep_bouts = 0  # 当天睡眠段数（入睡次数）
        self._last_date = self._today_str()

    @staticmethod
    def _today_str() -> str:
        return datetime.now().strftime("%Y-%m-%d")

    def set_bed_region(self, region: tuple[float, float, float, float] | None) -> None:
        """设置床区 bbox（归一化 x1,y1,x2,y2），由调用方用 yolo26s 检测 bed 后传入。"""
        self._bed_region = region

    def _on_bed(self, center: tuple[float, float] | None, lying: bool) -> bool:
        """人框中心是否落在床区内且处于躺卧。"""
        if self._bed_region is None or center is None or not lying:
            return False
        x, y = center
        bx1, by1, bx2, by2 = self._bed_region
        return bx1 <= x <= bx2 and by1 <= y <= by2

    def update(self, meta: dict[str, Any], timestamp_sec: float) -> None:
        """每帧喂入轻量信息。meta 含 person_detected / center(x,y) / lying / bed_region(可选)。"""
        ts = float(timestamp_sec)
        dt = (ts - self._last_ts) if self._last_ts is not None else 1.0 / 25.0
        self._last_ts = ts

        detected = bool(meta.get("person_detected", False))
        lying = bool(meta.get("lying", False))
        center = meta.get("center")

        if meta.get("bed_region") is not None:
            self._bed_region = tuple(meta["bed_region"])

        # 移动判断：人框中心位移是否超过阈值
        moving = False
        if center is not None and self._last_center is not None:
            dist = ((center[0] - self._last_center[0]) ** 2 + (center[1] - self._last_center[1]) ** 2) ** 0.5
            moving = dist >= self.config.still_move_threshold
        if center is not None:
            self._last_center = center

        on_bed = self._on_bed(center, lying) if detected else False

        if self._state == "awake_out":
            if on_bed:
                self._state = "in_bed_awake"
                self._still_run = 0.0

        elif self._state == "in_bed_awake":
            if on_bed:
                if moving:
                    self._still_run = 0.0  # 在床上动（还没入睡）
                else:
                    self._still_run += dt
                    if self._still_run >= self.config.asleep_static_seconds:
                        self._state = "asleep"
                        self._still_run = 0.0
                        self._sleep_bouts += 1
            else:
                self._state = "awake_out"  # 还没睡着就离开，不算起夜
                self._still_run = 0.0

        elif self._state == "asleep":
            self._sleep_sec += dt
            if on_bed:
                self._away_run = 0.0  # 睡着时的翻身/小动不算醒
            else:
                self._away_run += dt
                if self._away_run >= self.config.arousal_min_away_seconds:
                    self._arousals += 1
                    self._away_run = 0.0
                    self._state = "awake_out"  # 起夜：离床够久，醒来

        # 跨天重置（自然日；睡眠跨天切分是简化处理，正式接入可改为按睡眠段归属醒来日）
        today = self._today_str()
        if today != self._last_date:
            self._last_date = today
            self.reset_daily()

    def get_daily_features(self) -> dict[str, float | None]:
        """返回 DRI sleep_fragmentation 维度值（events/h；无睡眠数据返回 None）。"""
        sleep_hours = self._sleep_sec / 3600.0
        frag = (self._arousals / sleep_hours) if sleep_hours > 0 else None
        return {"sleep_fragmentation": round(frag, 3) if frag is not None else None}

    def summary(self) -> dict[str, Any]:
        """当天睡眠汇总（供报告/日志用）。"""
        sleep_hours = self._sleep_sec / 3600.0
        return {
            "state": self._state,
            "sleep_hours": round(sleep_hours, 2),
            "arousals": self._arousals,
            "sleep_bouts": self._sleep_bouts,
            "sleep_fragmentation": round(self._arousals / sleep_hours, 3) if sleep_hours > 0 else None,
        }

    def reset_daily(self) -> None:
        """重置当天累计（跨天或 DRI 日评估后调用）。"""
        self._sleep_sec = 0.0
        self._arousals = 0
        self._sleep_bouts = 0


if __name__ == "__main__":
    # 自测：模拟一夜睡眠（上床 → 15 分钟入睡 → 起夜 5 分钟 → 回床再睡 → 起床）
    m = BedroomSleepMonitor()
    m.set_bed_region((0.2, 0.3, 0.8, 0.9))
    t = 0.0

    def feed(seconds: int, detected: bool, lying: bool, center: tuple[float, float] | None) -> None:
        global t
        for _ in range(seconds):
            t += 1.0
            m.update({"person_detected": detected, "lying": lying, "center": center}, t)

    feed(900, True, True, (0.5, 0.6))  # 上床躺下静止 15 分钟 → 入睡
    print("入睡后:", m.summary())
    feed(3 * 3600 - 900, True, True, (0.5, 0.6))  # 睡到 3 小时
    feed(300, False, False, None)  # 离床 5 分钟 → 起夜 1 次
    print("起夜后:", m.summary())
    feed(900, True, True, (0.5, 0.6))  # 回床再静止 15 分钟 → 再入睡
    feed(3 * 3600, True, True, (0.5, 0.6))  # 睡到起床
    print("最终:", m.summary())
    print("DRI 特征:", m.get_daily_features())
