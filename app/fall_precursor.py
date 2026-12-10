"""摔倒前兆检测模块。

基于 YOLO Pose 关键点序列，检测「有前兆型摔倒」在发生前的失衡信号，
用于在摔倒真正发生之前给出预警。

检测的前兆信号（都可从 build_row 输出的关键点特征算出）：
    - 身体倾斜角变化率：身体倾斜角（肩→脚踝连线与竖直夹角）突然快速增大
    - 重心竖直加速度：身体框中心点 y 突然加速下坠
    - 步态抖动：髋部关键点水平坐标的滑动标准差突然增大

输出：摔倒风险分（0~100）和是否触发前兆预警。

这是「规则版」第一版，用于验证信号和提前量；后续可在此基础上训练学习模型。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PrecursorConfig:
    """前兆检测阈值配置。所有参数集中在这里，方便调试时修改。"""

    window_size: int = 12  # 滑动窗口帧数（用于步态抖动等统计）
    confirm_frames: int = 3  # 连续触发多少帧才确认前兆预警
    cooldown_seconds: float = 8.0  # 两次前兆预警之间的最小间隔

    # 身体倾斜（度）
    tilt_angle_threshold: float = 22.0  # 身体倾斜角阈值，超过即认为明显倾斜
    tilt_rate_threshold: float = 15.0  # 倾斜角变化率阈值（度/秒）

    # 重心下坠加速度（归一化，1/秒²）
    drop_accel_threshold: float = 0.05

    # 步态抖动（归一化）
    jitter_threshold: float = 0.04

    # 步频（步/秒），脚踝竖直摆动周期估算
    gait_window_seconds: float = 5.0  # 步频观察窗口时长

    # 扶墙/扶靠：手腕靠近画面边缘（固定客厅场景，墙通常在画面边缘）
    edge_support_threshold: float = 0.08  # 手腕到画面边缘的归一化距离阈值
    edge_support_confirm_frames: int = 4  # 持续靠近边缘多少帧算扶墙

    # 起身过快：从坐到站转变耗时过短（体位性低血压诱因）
    sit_ratio_threshold: float = 1.0  # 宽高比大于此值视为坐姿
    stand_ratio_threshold: float = 0.7  # 宽高比小于此值视为站姿
    stand_up_max_seconds: float = 0.6  # 起身耗时小于此值视为起身过快

    # 危险区域：老人靠近预标注的家具硬边/角点区域时，放大其它前兆信号的风险
    danger_proximity_threshold: float = 0.15  # 人体框到危险区域的归一化距离阈值


@dataclass
class PrecursorResult:
    """一帧的前兆检测结果。"""

    risk_score: float  # 摔倒风险分 0~100
    is_precursor: bool  # 是否触发前兆预警
    signals: dict[str, float] = field(default_factory=dict)  # 各信号当前值


@dataclass
class _FrameSample:
    timestamp_sec: float
    body_angle: float  # 身体倾斜角（度）
    center_y_norm: float  # 归一化身体中心 y
    hip_x_norm: float  # 归一化髋部中心 x
    bbox_ratio: float  # 人体框宽高比（宽/高）


class PrecursorDetector:
    """摔倒前兆检测器。

    用法：逐帧调用 update(pose_row, timestamp_sec)，pose_row 为 build_row 输出的
    关键点特征字典。内部维护滑动窗口计算前兆信号。
    """

    def __init__(
        self,
        config: PrecursorConfig | None = None,
        danger_zones: list[tuple[float, float, float, float]] | None = None,
    ) -> None:
        self.config = config or PrecursorConfig()
        self.danger_zones = danger_zones or []  # 归一化坐标 (x1, y1, x2, y2)
        self.history: deque[_FrameSample] = deque(maxlen=self.config.window_size)
        self._ankle_history: deque[tuple[float, float]] = deque()  # (timestamp_sec, ankle_y_norm)
        self._consecutive_hits = 0
        self._edge_support_frames = 0
        self._rise_state = "unknown"  # sitting / rising / standing
        self._rising_start: float | None = None
        self._stand_up_event = False  # 本帧是否检测到起身过快
        self._last_alert_at: float | None = None

    def update(self, pose_row: dict[str, Any] | None, timestamp_sec: float) -> PrecursorResult:
        sample = self._build_sample(pose_row, timestamp_sec)
        if sample is None:
            # 无人或关键点缺失：重置历史，信号归零
            self.history.clear()
            self._ankle_history.clear()
            self._consecutive_hits = 0
            self._rise_state = "unknown"
            self._rising_start = None
            self._stand_up_event = False
            return PrecursorResult(risk_score=0.0, is_precursor=False, signals={})

        self.history.append(sample)
        self._update_ankle(pose_row, timestamp_sec)
        self._update_rise_state(sample.bbox_ratio, timestamp_sec)

        signals = self._compute_signals()
        if signals is None:
            return PrecursorResult(risk_score=0.0, is_precursor=False, signals={})

        # 步频：慢信号，输出供外层和个性化使用，不参与瞬时前兆告警
        signals["cadence"] = self._estimate_cadence()

        # 扶墙/扶靠：手腕靠近画面边缘的程度
        signals["hand_support"] = self._compute_hand_support(pose_row)

        # 危险区域：人体框到预标注危险区域的接近程度
        signals["danger_proximity"] = self._compute_danger_proximity(pose_row)

        risk_score, is_precursor = self._evaluate(signals, timestamp_sec)
        return PrecursorResult(risk_score=risk_score, is_precursor=is_precursor, signals=signals)

    def _build_sample(self, pose_row: dict[str, Any] | None, timestamp_sec: float) -> _FrameSample | None:
        if not pose_row or not pose_row.get("person_detected"):
            return None
        body_angle = _safe_float(pose_row.get("body_angle_from_vertical"))
        center_y = _safe_float(pose_row.get("bbox_center_y"))
        frame_h = _safe_float(pose_row.get("frame_height"))
        if body_angle is None or center_y is None or frame_h is None or frame_h <= 0:
            return None

        bbox_ratio = _safe_float(pose_row.get("bbox_width_height_ratio"))
        if bbox_ratio is None:
            bbox_ratio = 0.5

        left_hip_x = _safe_float(pose_row.get("pose_left_hip_x_norm"))
        right_hip_x = _safe_float(pose_row.get("pose_right_hip_x_norm"))
        hip_x = _mean([left_hip_x, right_hip_x])
        if hip_x is None:
            hip_x = 0.5

        return _FrameSample(
            timestamp_sec=float(timestamp_sec),
            body_angle=body_angle,
            center_y_norm=center_y / frame_h,
            hip_x_norm=hip_x,
            bbox_ratio=bbox_ratio,
        )

    def _update_rise_state(self, ratio: float, timestamp_sec: float) -> None:
        """起身状态机：检测「坐 → 站」转变耗时，过快则标记起身过快事件。"""
        cfg = self.config
        self._stand_up_event = False

        if ratio > cfg.sit_ratio_threshold:
            self._rise_state = "sitting"
        elif ratio < cfg.stand_ratio_threshold:
            # 站姿：若之前在起身中，则完成起身，算耗时
            if self._rise_state == "rising" and self._rising_start is not None:
                duration = timestamp_sec - self._rising_start
                if duration < cfg.stand_up_max_seconds:
                    self._stand_up_event = True
            self._rise_state = "standing"
            self._rising_start = None
        else:
            # 过渡区（起身中）
            if self._rise_state == "sitting":
                self._rising_start = timestamp_sec  # 开始起身
            self._rise_state = "rising"

    def _update_ankle(self, pose_row: dict[str, Any], timestamp_sec: float) -> None:
        """维护脚踝 y 坐标的滑动窗口（用于估算步频）。"""
        ankle_y = _mean(
            [
                _safe_float(pose_row.get("pose_left_ankle_y_norm")),
                _safe_float(pose_row.get("pose_right_ankle_y_norm")),
            ]
        )
        if ankle_y is None:
            return
        self._ankle_history.append((float(timestamp_sec), ankle_y))
        cutoff = float(timestamp_sec) - self.config.gait_window_seconds
        while self._ankle_history and self._ankle_history[0][0] < cutoff:
            self._ankle_history.popleft()

    def _estimate_cadence(self) -> float:
        """用脚踝竖直摆动的峰值计数估算步频（步/秒）。"""
        if len(self._ankle_history) < 5:
            return 0.0

        values = [point[1] for point in self._ankle_history]
        # 3 点移动平均平滑，抑制噪声造成的假峰
        smoothed = values[:]
        for i in range(1, len(values) - 1):
            smoothed[i] = (values[i - 1] + values[i] + values[i + 1]) / 3.0

        peaks = 0
        last_peak_idx = -10
        for i in range(1, len(smoothed) - 1):
            # 脚落地时 ankle_y 局部极大（画面 y 向下，落地时脚最低）
            if smoothed[i] > smoothed[i - 1] and smoothed[i] > smoothed[i + 1]:
                if i - last_peak_idx >= 3:  # 最小峰间隔，避免噪声假峰
                    peaks += 1
                    last_peak_idx = i

        duration = self._ankle_history[-1][0] - self._ankle_history[0][0]
        if duration <= 0:
            return 0.0
        return peaks / duration

    def _compute_hand_support(self, pose_row: dict[str, Any]) -> float:
        """手腕到画面边缘的接近程度（0~1，1 = 紧贴边缘，即扶墙）。"""
        wrists = [
            (_safe_float(pose_row.get("pose_left_wrist_x_norm")), _safe_float(pose_row.get("pose_left_wrist_y_norm"))),
            (_safe_float(pose_row.get("pose_right_wrist_x_norm")), _safe_float(pose_row.get("pose_right_wrist_y_norm"))),
        ]
        min_dist = 1.0
        for wx, wy in wrists:
            if wx is None or wy is None:
                continue
            dist = min(wx, 1.0 - wx, wy, 1.0 - wy)  # 到最近画面边缘的距离
            min_dist = min(min_dist, dist)
        if min_dist >= self.config.edge_support_threshold:
            return 0.0
        return 1.0 - min_dist / self.config.edge_support_threshold

    def _compute_danger_proximity(self, pose_row: dict[str, Any]) -> float:
        """人体框到最近危险区域的接近程度（0~1，1 = 紧贴/重叠）。"""
        if not self.danger_zones:
            return 0.0
        x1 = _safe_float(pose_row.get("bbox_x1"))
        y1 = _safe_float(pose_row.get("bbox_y1"))
        x2 = _safe_float(pose_row.get("bbox_x2"))
        y2 = _safe_float(pose_row.get("bbox_y2"))
        fw = _safe_float(pose_row.get("frame_width"))
        fh = _safe_float(pose_row.get("frame_height"))
        if None in (x1, y1, x2, y2, fw, fh) or fw <= 0 or fh <= 0:
            return 0.0

        bx1, by1 = x1 / fw, y1 / fh
        bx2, by2 = x2 / fw, y2 / fh
        min_dist = 1.0
        for zx1, zy1, zx2, zy2 in self.danger_zones:
            min_dist = min(min_dist, _rect_distance(bx1, by1, bx2, by2, zx1, zy1, zx2, zy2))

        if min_dist >= self.config.danger_proximity_threshold:
            return 0.0
        return 1.0 - min_dist / self.config.danger_proximity_threshold

    def _compute_signals(self) -> dict[str, float] | None:
        if len(self.history) < 3:
            return None

        frames = list(self.history)

        # 身体倾斜角变化率（度/秒）：最近两帧的差分
        dt = frames[-1].timestamp_sec - frames[-2].timestamp_sec
        if dt <= 0:
            return None
        tilt_rate = (frames[-1].body_angle - frames[-2].body_angle) / dt
        body_angle = frames[-1].body_angle

        # 重心竖直加速度（归一化，1/秒²）：中心 y 的二阶差分
        velocities = [
            (frames[i].center_y_norm - frames[i - 1].center_y_norm)
            / max(frames[i].timestamp_sec - frames[i - 1].timestamp_sec, 1e-6)
            for i in range(1, len(frames))
        ]
        drop_accel = (velocities[-1] - velocities[-2]) / max(frames[-1].timestamp_sec - frames[-2].timestamp_sec, 1e-6)

        # 步态抖动：髋部中心 x 的滑动标准差
        hip_x_values = [frame.hip_x_norm for frame in frames]
        jitter = float(np.std(hip_x_values))

        # 起身速度：人体框宽高比下降速度（正值 = 变瘦 = 从坐到站）
        ratio_drop = (frames[-2].bbox_ratio - frames[-1].bbox_ratio) / dt
        stand_up_speed = max(0.0, ratio_drop)

        return {
            "body_angle": body_angle,
            "tilt_rate": tilt_rate,
            "drop_accel": drop_accel,
            "jitter": jitter,
            "stand_up_speed": stand_up_speed,
            "ratio": frames[-1].bbox_ratio,
        }

    def _evaluate(self, signals: dict[str, float], timestamp_sec: float) -> tuple[float, bool]:
        cfg = self.config

        # 更新扶墙持续帧数
        if signals.get("hand_support", 0.0) > 0.0:
            self._edge_support_frames += 1
        else:
            self._edge_support_frames = 0
        edge_support_triggered = self._edge_support_frames >= cfg.edge_support_confirm_frames

        # 起身过快：事件级信号（状态机在 _update_rise_state 中检测）
        stand_up_triggered = self._stand_up_event

        # 危险区域放大：靠近危险区域 + 步态不稳 = 更高风险
        near_danger = signals.get("danger_proximity", 0.0) > 0.0
        danger_triggered = near_danger and (
            signals["tilt_rate"] >= cfg.tilt_rate_threshold
            or signals["jitter"] >= cfg.jitter_threshold
            or signals["drop_accel"] >= cfg.drop_accel_threshold
        )

        # 各信号贡献的分数（0~100 加权合成）
        tilt_score = _clip_ratio(signals["tilt_rate"], cfg.tilt_rate_threshold, 30.0)
        drop_score = _clip_ratio(signals["drop_accel"], cfg.drop_accel_threshold, 30.0)
        jitter_score = _clip_ratio(signals["jitter"], cfg.jitter_threshold, 20.0)
        angle_score = _clip_ratio(signals["body_angle"], cfg.tilt_angle_threshold, 20.0)
        support_score = 20.0 if edge_support_triggered else (signals.get("hand_support", 0.0) * 20.0)
        stand_up_score = 20.0 if self._stand_up_event else 0.0
        danger_score = signals.get("danger_proximity", 0.0) * 20.0
        risk_score = round(min(100.0, tilt_score + drop_score + jitter_score + angle_score + support_score + stand_up_score + danger_score), 1)

        # 是否触发：任一强信号（含持续扶墙、起身过快、危险区域+步态不稳）
        strong_signal = (
            (signals["tilt_rate"] >= cfg.tilt_rate_threshold and signals["body_angle"] >= cfg.tilt_angle_threshold)
            or signals["drop_accel"] >= cfg.drop_accel_threshold
            or signals["jitter"] >= cfg.jitter_threshold
            or edge_support_triggered
            or stand_up_triggered
            or danger_triggered
        )
        if strong_signal:
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = 0

        is_precursor = False
        if self._stand_up_event:
            # 起身过快是事件级信号，直接触发（受冷却约束）
            if self._last_alert_at is None or (timestamp_sec - self._last_alert_at) >= cfg.cooldown_seconds:
                is_precursor = True
                self._last_alert_at = timestamp_sec
        elif self._consecutive_hits >= cfg.confirm_frames:
            if self._last_alert_at is None or (timestamp_sec - self._last_alert_at) >= cfg.cooldown_seconds:
                is_precursor = True
                self._last_alert_at = timestamp_sec

        return risk_score, is_precursor


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
        if np.isnan(result):
            return None
        return result
    except (TypeError, ValueError):
        return None


def _mean(values: list[float | None]) -> float | None:
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    return float(np.mean(valid))


def _clip_ratio(value: float, threshold: float, max_score: float) -> float:
    if threshold <= 0:
        return 0.0
    ratio = max(0.0, value) / threshold
    return min(1.0, ratio) * max_score


def _rect_distance(
    ax1: float, ay1: float, ax2: float, ay2: float,
    bx1: float, by1: float, bx2: float, by2: float,
) -> float:
    """两个轴对齐矩形的最短距离（重叠为 0）。"""
    dx = max(ax1 - bx2, bx1 - ax2, 0.0)
    dy = max(ay1 - by2, by1 - ay2, 0.0)
    return float((dx * dx + dy * dy) ** 0.5)


DANGER_ZONE_CLASSES = {"chair", "couch", "bed", "dining table", "potted plant"}


def detect_danger_zones(
    frame: np.ndarray,
    object_model: Any,
    conf: float = 0.35,
) -> list[tuple[float, float, float, float]]:
    """用通用物体检测模型（yolo26s）检测家具，返回归一化危险区域框。

    固定摄像头场景下，家具位置基本不变，启动时检测一次即可。返回的每个区域
    为归一化坐标 (x1, y1, x2, y2)，可直接作为 PrecursorDetector 的 danger_zones。
    """
    result = object_model.predict(frame, verbose=False, conf=conf)[0]
    zones: list[tuple[float, float, float, float]] = []
    if result.boxes is None:
        return zones

    names = result.names
    boxes = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    height, width = frame.shape[:2]

    for box, class_id in zip(boxes, classes):
        label = str(names.get(int(class_id), int(class_id)))
        if label in DANGER_ZONE_CLASSES:
            x1, y1, x2, y2 = [float(value) for value in box]
            zones.append((x1 / width, y1 / height, x2 / width, y2 / height))
    return zones
