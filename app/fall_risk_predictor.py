"""步频/步态为主的跌倒风险预测模块。

该模块不判断“已经跌倒”，而是判断老人当前步态/姿态是否明显偏离个人平时范围，
输出“跌倒风险上升提示”。心理模块和 DRI 可以作为外部辅助分传入，但不作为主判断依据。

输入使用 scripts/features/export_yolo_pose_features.py 的 build_row() 逐帧结果。
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


QUALITY_MIN_DETECTED_RATIO = 0.60
QUALITY_MIN_KEYPOINTS = 8.0
QUALITY_MIN_PERSON_SIZE = 0.015
QUALITY_MAX_CENTER_VELOCITY_VAR = 100.0


@dataclass
class FallRiskConfig:
    """跌倒风险预测配置。"""

    window_seconds: float = 60.0
    min_window_frames: int = 20
    min_window_coverage_ratio: float = 1.0
    min_baseline_windows: int = 20
    baseline_max_windows: int = 500
    z_mild: float = 2.0
    z_high: float = 3.0
    baseline_path: str | Path = "data/fall_risk/baseline.json"

    gait_weight: float = 0.90
    dri_weight: float = 0.10
    recent_fall_boost: float = 20.0
    multiple_fall_boost: float = 30.0
    baseline_free_diagnostics: bool = True


@dataclass
class MetricSpec:
    key: str
    name: str
    direction: str  # higher / lower / both
    weight: float
    unit: str = ""


METRICS: list[MetricSpec] = [
    MetricSpec("cadence", "步频", "lower", 0.14, "步/秒"),
    MetricSpec("cadence_variability", "步频波动", "higher", 0.10),
    MetricSpec("stop_go_count", "走走停停次数", "higher", 0.08, "次/分钟"),
    MetricSpec("center_sway_x", "身体左右晃动", "higher", 0.13),
    MetricSpec("center_velocity_var", "移动速度波动", "higher", 0.11),
    MetricSpec("trunk_angle", "躯干倾斜角", "higher", 0.12, "度"),
    MetricSpec("trunk_angle_var", "躯干角波动", "higher", 0.10),
    MetricSpec("body_angle", "身体整体倾斜角", "higher", 0.08, "度"),
    MetricSpec("knee_angle_range", "膝关节活动范围", "lower", 0.09, "度"),
    MetricSpec("left_right_asymmetry", "左右下肢不对称", "higher", 0.05),
]


@dataclass
class _FrameSample:
    timestamp_sec: float
    detected: bool
    center_x: float | None = None
    center_y: float | None = None
    person_size: float | None = None
    keypoints: float | None = None
    trunk_angle: float | None = None
    body_angle: float | None = None
    left_knee_angle: float | None = None
    right_knee_angle: float | None = None
    left_ankle_y: float | None = None
    right_ankle_y: float | None = None
    left_ankle_amp: float | None = None
    right_ankle_amp: float | None = None


class FallRiskPredictor:
    """基于个人基线的步频/步态跌倒风险预测器。"""

    def __init__(self, config: FallRiskConfig | None = None) -> None:
        self.config = config or FallRiskConfig()
        self.baseline_path = Path(self.config.baseline_path)
        self.samples: deque[_FrameSample] = deque()
        self.baseline_windows: list[dict[str, float]] = []
        self.baseline_stats: dict[str, dict[str, float]] = {}
        self._last_report_at: float | None = None
        self._load_baseline()

    def update(
        self,
        pose_row: dict[str, Any] | None,
        timestamp_sec: float,
        dri_score: float | None = None,
        recent_fall_events: int = 0,
    ) -> dict[str, Any] | None:
        """喂入一帧 pose row。窗口足够时返回风险报告，否则返回 None。

        dri_score / recent_fall_events 为外部辅助分，透传给 evaluate_metrics 融合。
        """
        sample = self._sample_from_row(pose_row, timestamp_sec)
        self.samples.append(sample)
        cutoff = timestamp_sec - self.config.window_seconds
        while self.samples and self.samples[0].timestamp_sec < cutoff:
            self.samples.popleft()
        if len(self.samples) < self.config.min_window_frames:
            return None
        window_duration = self.samples[-1].timestamp_sec - self.samples[0].timestamp_sec
        min_window_duration = self.config.window_seconds * self.config.min_window_coverage_ratio
        if window_duration < min_window_duration:
            return None
        # 避免每帧重复输出，约每个窗口 1/3 输出一次。
        min_interval = max(5.0, self.config.window_seconds / 3.0)
        if self._last_report_at is not None and timestamp_sec - self._last_report_at < min_interval:
            return None
        self._last_report_at = timestamp_sec
        window_samples = list(self.samples)
        metrics = compute_window_metrics(window_samples)
        report = self.evaluate_metrics(metrics, dri_score=dri_score, recent_fall_events=recent_fall_events)
        report["video_timestamp_sec"] = round(float(timestamp_sec), 3)
        report["window_start_sec"] = round(float(window_samples[0].timestamp_sec), 3) if window_samples else None
        report["window_end_sec"] = round(float(window_samples[-1].timestamp_sec), 3) if window_samples else None
        report["sample_count"] = len(window_samples)
        return report

    def reset_window(self) -> None:
        """清空当前短时窗口，但保留已经学习到的个人基线。"""
        self.samples.clear()
        self._last_report_at = None

    def observe_normal_window(self, metrics: dict[str, float]) -> bool:
        """把一个确认正常的窗口加入个人基线。返回 True 表示基线已可用。"""
        if not _quality_ok(metrics):
            return self.baseline_ready
        clean = {spec.key: float(metrics[spec.key]) for spec in METRICS if spec.key in metrics}
        if len(clean) < 5:
            return self.baseline_ready
        self.baseline_windows.append(clean)
        if len(self.baseline_windows) > self.config.baseline_max_windows:
            self.baseline_windows = self.baseline_windows[-self.config.baseline_max_windows:]
        self._recompute_baseline()
        self._save_baseline()
        return self.baseline_ready

    def evaluate_metrics(
        self,
        metrics: dict[str, float],
        dri_score: float | None = None,
        recent_fall_events: int = 0,
    ) -> dict[str, Any]:
        """根据当前窗口指标 + 可选 DRI 分数输出风险报告。"""
        quality = _quality_report(metrics)
        metric_reports: list[dict[str, Any]] = []
        gait_score = 0.0
        weight_sum = 0.0
        reasons: list[str] = []
        baseline_was_ready = self.baseline_ready

        diagnostic = _baseline_free_diagnostic(metrics, quality)
        score_basis = "personal_baseline"

        if baseline_was_ready and quality["usable"]:
            for spec in METRICS:
                if spec.key not in metrics or spec.key not in self.baseline_stats:
                    continue
                value = float(metrics[spec.key])
                stat = self.baseline_stats[spec.key]
                mean = stat["mean"]
                std = max(stat["std"], 1e-6)
                z = (value - mean) / std
                risk_z = _directional_z(z, spec.direction)
                metric_score = _z_to_score(risk_z, self.config.z_mild, self.config.z_high)
                contribution = metric_score * spec.weight
                gait_score += contribution
                weight_sum += spec.weight
                level = _metric_level(risk_z, self.config.z_mild, self.config.z_high)
                item = {
                    "key": spec.key,
                    "name": spec.name,
                    "value": round(value, 4),
                    "unit": spec.unit,
                    "baseline_mean": round(mean, 4),
                    "baseline_std": round(std, 4),
                    "z_score": round(z, 3),
                    "risk_z": round(risk_z, 3),
                    "risk_level": level,
                }
                metric_reports.append(item)
                if level != "正常":
                    reasons.append(_reason_text(spec, value, mean, level))
            gait_score = gait_score / max(weight_sum, 1e-6)
        elif quality["usable"]:
            self.observe_normal_window(metrics)
            if self.config.baseline_free_diagnostics:
                gait_score = diagnostic["score"]
                reasons.extend(diagnostic["reasons"])
                score_basis = "baseline_free_diagnostic"
        elif self.config.baseline_free_diagnostics:
            gait_score = diagnostic["score"]
            reasons.extend(diagnostic["reasons"])
            score_basis = "baseline_free_diagnostic"

        gait_score = round(min(100.0, max(0.0, gait_score)), 1)
        final_score = gait_score
        modifiers: list[dict[str, Any]] = []
        if dri_score is not None:
            final_score = final_score * self.config.gait_weight + float(dri_score) * self.config.dri_weight
            modifiers.append({"key": "dri", "name": "DRI 风险指数", "value": round(float(dri_score), 1)})
        if recent_fall_events > 0:
            boost = self.config.multiple_fall_boost if recent_fall_events >= 2 else self.config.recent_fall_boost
            final_score += boost
            modifiers.append({
                "key": "recent_fall_events",
                "name": "近期跌倒史",
                "value": int(recent_fall_events),
                "score_boost": boost,
            })

        final_score = round(min(100.0, max(0.0, final_score)), 1)
        if not quality["usable"]:
            level = "窗口不可信"
        elif not baseline_was_ready:
            level = "基线收集中"
        else:
            level = _risk_level(final_score)
        return {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "risk_score": final_score,
            "risk_level": level,
            "diagnostic_risk_level": _risk_level(final_score),
            "gait_score": gait_score,
            "score_basis": score_basis,
            "baseline_status": "ready" if baseline_was_ready else "collecting",
            "baseline_windows": len(self.baseline_windows),
            "quality": quality,
            "main_reasons": reasons[:5] if reasons else _default_reasons(self.baseline_ready, quality),
            "metrics": metric_reports,
            "raw_metrics": {k: round(float(v), 4) for k, v in metrics.items() if isinstance(v, (int, float))},
            "risk_modifiers": modifiers,
        }

    @property
    def baseline_ready(self) -> bool:
        return len(self.baseline_windows) >= self.config.min_baseline_windows and bool(self.baseline_stats)

    def _recompute_baseline(self) -> None:
        stats: dict[str, dict[str, float]] = {}
        for spec in METRICS:
            values = [row[spec.key] for row in self.baseline_windows if spec.key in row]
            min_values = max(1, min(self.config.min_baseline_windows, self.config.min_baseline_windows // 2 or 1))
            if len(values) < min_values:
                continue
            arr = np.asarray(values, dtype=np.float64)
            stats[spec.key] = {
                "mean": float(arr.mean()),
                "std": float(max(arr.std(ddof=0), _min_std(spec.key))),
                "n": int(len(arr)),
            }
        self.baseline_stats = stats

    def _load_baseline(self) -> None:
        if not self.baseline_path.exists():
            return
        try:
            data = json.loads(self.baseline_path.read_text(encoding="utf-8"))
            self.baseline_windows = list(data.get("windows", []))[-self.config.baseline_max_windows:]
            self.baseline_stats = dict(data.get("stats", {}))
        except (OSError, json.JSONDecodeError, TypeError):
            self.baseline_windows = []
            self.baseline_stats = {}

    def _save_baseline(self) -> None:
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "window_seconds": self.config.window_seconds,
            "min_baseline_windows": self.config.min_baseline_windows,
            "windows": self.baseline_windows,
            "stats": self.baseline_stats,
        }
        self.baseline_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _sample_from_row(pose_row: dict[str, Any] | None, timestamp_sec: float) -> _FrameSample:
        if not pose_row or not pose_row.get("person_detected"):
            return _FrameSample(timestamp_sec=float(timestamp_sec), detected=False)
        fw = _num(pose_row.get("frame_width")) or 1.0
        fh = _num(pose_row.get("frame_height")) or 1.0
        bbox_cx = _num(pose_row.get("bbox_center_x"))
        bbox_cy = _num(pose_row.get("bbox_center_y"))
        return _FrameSample(
            timestamp_sec=float(timestamp_sec),
            detected=True,
            center_x=(bbox_cx / fw) if bbox_cx is not None else None,
            center_y=(bbox_cy / fh) if bbox_cy is not None else None,
            person_size=_num(pose_row.get("bbox_area_ratio")),
            keypoints=_num(pose_row.get("valid_keypoints")),
            trunk_angle=_num(pose_row.get("trunk_angle_from_vertical")),
            body_angle=_num(pose_row.get("body_angle_from_vertical")),
            left_knee_angle=_joint_angle(pose_row, "left_hip", "left_knee", "left_ankle"),
            right_knee_angle=_joint_angle(pose_row, "right_hip", "right_knee", "right_ankle"),
            left_ankle_y=_num(pose_row.get("pose_left_ankle_y_norm")),
            right_ankle_y=_num(pose_row.get("pose_right_ankle_y_norm")),
            left_ankle_amp=_num(pose_row.get("pose_left_ankle_x_norm")),
            right_ankle_amp=_num(pose_row.get("pose_right_ankle_x_norm")),
        )


def compute_window_metrics(samples: list[_FrameSample]) -> dict[str, float]:
    detected = [s for s in samples if s.detected]
    duration = max(samples[-1].timestamp_sec - samples[0].timestamp_sec, 1e-6) if samples else 0.0
    metrics: dict[str, float] = {
        "person_detected_ratio": len(detected) / max(len(samples), 1),
        "window_seconds": duration,
    }
    if not detected:
        return metrics

    metrics["keypoint_quality"] = _mean([s.keypoints for s in detected])
    metrics["person_size_ratio"] = _mean([s.person_size for s in detected])
    centers = [(s.timestamp_sec, s.center_x, s.center_y) for s in detected if s.center_x is not None and s.center_y is not None]
    if len(centers) >= 3:
        xs = np.asarray([c[1] for c in centers], dtype=np.float64)
        ys = np.asarray([c[2] for c in centers], dtype=np.float64)
        ts = np.asarray([c[0] for c in centers], dtype=np.float64)
        metrics["center_sway_x"] = float(xs.std())
        metrics["center_sway_y"] = float(ys.std())
        dt = np.maximum(np.diff(ts), 1e-6)
        dx = np.diff(xs)
        dy = np.diff(ys)
        speed = np.sqrt(dx * dx + dy * dy) / dt
        metrics["center_velocity_var"] = float(speed.var()) if len(speed) else 0.0
        metrics["stop_go_count"] = _stop_go_count(speed, duration)

    trunk_angles = [s.trunk_angle for s in detected if s.trunk_angle is not None]
    body_angles = [s.body_angle for s in detected if s.body_angle is not None]
    metrics["trunk_angle"] = _mean(trunk_angles)
    metrics["trunk_angle_var"] = float(np.std(trunk_angles)) if trunk_angles else 0.0
    metrics["body_angle"] = _mean(body_angles)

    left_knees = [s.left_knee_angle for s in detected if s.left_knee_angle is not None]
    right_knees = [s.right_knee_angle for s in detected if s.right_knee_angle is not None]
    knee_ranges = []
    if len(left_knees) >= 2:
        knee_ranges.append(max(left_knees) - min(left_knees))
    if len(right_knees) >= 2:
        knee_ranges.append(max(right_knees) - min(right_knees))
    metrics["knee_angle_range"] = _mean(knee_ranges)

    left_amp = _range([s.left_ankle_amp for s in detected])
    right_amp = _range([s.right_ankle_amp for s in detected])
    if left_amp is not None and right_amp is not None:
        metrics["left_right_asymmetry"] = abs(left_amp - right_amp) / max(left_amp + right_amp, 1e-6)
    else:
        metrics["left_right_asymmetry"] = 0.0

    metrics["cadence"] = _estimate_cadence(detected)
    metrics["cadence_variability"] = _cadence_variability(detected)
    return {k: float(v) for k, v in metrics.items() if v is not None and not math.isnan(float(v))}


def _estimate_cadence(samples: list[_FrameSample]) -> float:
    series = [(s.timestamp_sec, _mean([s.left_ankle_y, s.right_ankle_y])) for s in samples]
    series = [(t, y) for t, y in series if y is not None]
    if len(series) < 6:
        return 0.0
    ys = [y for _, y in series]
    smoothed = ys[:]
    for i in range(1, len(ys) - 1):
        smoothed[i] = (ys[i - 1] + ys[i] + ys[i + 1]) / 3.0
    peaks = 0
    last_peak = -10
    for i in range(1, len(smoothed) - 1):
        if smoothed[i] > smoothed[i - 1] and smoothed[i] > smoothed[i + 1] and i - last_peak >= 3:
            peaks += 1
            last_peak = i
    duration = series[-1][0] - series[0][0]
    return peaks / max(duration, 1e-6)


def _cadence_variability(samples: list[_FrameSample]) -> float:
    if len(samples) < 12:
        return 0.0
    chunks = np.array_split(samples, 3)
    values = [_estimate_cadence(list(chunk)) for chunk in chunks if len(chunk) >= 6]
    if len(values) < 2:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.std() / max(arr.mean(), 1e-6))


def _stop_go_count(speed: np.ndarray, duration: float) -> float:
    if len(speed) < 3 or duration <= 0:
        return 0.0
    moving = speed > 0.01
    stops = 0
    for i in range(1, len(moving)):
        if moving[i - 1] and not moving[i]:
            stops += 1
    return stops / max(duration / 60.0, 1e-6)


def _joint_angle(row: dict[str, Any], a: str, b: str, c: str) -> float | None:
    pa = _point(row, a)
    pb = _point(row, b)
    pc = _point(row, c)
    if pa is None or pb is None or pc is None:
        return None
    va = np.asarray(pa) - np.asarray(pb)
    vc = np.asarray(pc) - np.asarray(pb)
    denom = np.linalg.norm(va) * np.linalg.norm(vc)
    if denom <= 1e-6:
        return None
    cosv = float(np.clip(np.dot(va, vc) / denom, -1.0, 1.0))
    return math.degrees(math.acos(cosv))


def _point(row: dict[str, Any], name: str) -> tuple[float, float] | None:
    x = _num(row.get(f"pose_{name}_x_norm"))
    y = _num(row.get(f"pose_{name}_y_norm"))
    conf = _num(row.get(f"pose_{name}_conf"))
    if x is None or y is None or (conf is not None and conf < 0.2):
        return None
    return x, y


def _num(value: Any) -> float | None:
    try:
        if value is None:
            return None
        result = float(value)
        return None if math.isnan(result) else result
    except (TypeError, ValueError):
        return None


def _mean(values: list[float | None]) -> float:
    valid = [float(v) for v in values if v is not None]
    return float(np.mean(valid)) if valid else 0.0


def _range(values: list[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None]
    if len(valid) < 2:
        return None
    return max(valid) - min(valid)


def _quality_ok(metrics: dict[str, float]) -> bool:
    return (
        metrics.get("person_detected_ratio", 0.0) >= QUALITY_MIN_DETECTED_RATIO
        and metrics.get("keypoint_quality", 0.0) >= QUALITY_MIN_KEYPOINTS
        and metrics.get("person_size_ratio", 0.0) >= QUALITY_MIN_PERSON_SIZE
    )


def _quality_report(metrics: dict[str, float]) -> dict[str, Any]:
    issues = []
    if metrics.get("person_detected_ratio", 0.0) < QUALITY_MIN_DETECTED_RATIO:
        issues.append("人体检测比例不足")
    if metrics.get("keypoint_quality", 0.0) < QUALITY_MIN_KEYPOINTS:
        issues.append("关键点质量不足")
    if metrics.get("person_size_ratio", 0.0) < QUALITY_MIN_PERSON_SIZE:
        issues.append("人体画面占比过小")
    if metrics.get("center_velocity_var", 0.0) > QUALITY_MAX_CENTER_VELOCITY_VAR:
        issues.append("轨迹速度波动异常，疑似相机转动或跟踪跳变污染")
    return {
        "usable": not issues,
        "issues": issues,
        "person_detected_ratio": round(metrics.get("person_detected_ratio", 0.0), 3),
        "keypoint_quality": round(metrics.get("keypoint_quality", 0.0), 3),
        "person_size_ratio": round(metrics.get("person_size_ratio", 0.0), 4),
    }


def _directional_z(z: float, direction: str) -> float:
    if direction == "higher":
        return max(0.0, z)
    if direction == "lower":
        return max(0.0, -z)
    return abs(z)


def _z_to_score(risk_z: float, mild: float, high: float) -> float:
    if risk_z <= mild:
        return 0.0
    if risk_z >= high:
        return 100.0
    return (risk_z - mild) / max(high - mild, 1e-6) * 100.0


def _metric_level(risk_z: float, mild: float, high: float) -> str:
    if risk_z >= high:
        return "明显异常"
    if risk_z > mild:
        return "轻度异常"
    return "正常"


def _risk_level(score: float) -> str:
    if score < 30:
        return "低风险"
    if score < 55:
        return "关注"
    if score < 75:
        return "较高风险"
    return "高风险"


def _baseline_free_diagnostic(metrics: dict[str, float], quality: dict[str, Any]) -> dict[str, Any]:
    """无个人基线时的窗口诊断分。

    该分数只用于短视频实验和调试，不能替代个人基线就绪后的正式风险评分。
    """
    score = 0.0
    reasons: list[str] = []

    center_velocity_var = metrics.get("center_velocity_var", 0.0)
    if center_velocity_var > QUALITY_MAX_CENTER_VELOCITY_VAR:
        score += 45.0
        reasons.append("轨迹速度波动超过可信上限，疑似云台转动或跟踪跳变污染")
    elif center_velocity_var > 10.0:
        score += 25.0
        reasons.append("轨迹速度波动偏高，窗口稳定性存疑")
    elif center_velocity_var > 1.0:
        score += 12.0
        reasons.append("轨迹速度波动略高")

    stop_go_count = metrics.get("stop_go_count", 0.0)
    if stop_go_count >= 6.0:
        score += 22.0
        reasons.append("走走停停切换次数偏多")
    elif stop_go_count >= 3.0:
        score += 12.0
        reasons.append("走走停停切换次数略多")

    center_sway_x = metrics.get("center_sway_x", 0.0)
    if center_sway_x >= 0.20:
        score += 12.0
        reasons.append("人体框左右晃动幅度较大")
    elif center_sway_x >= 0.12:
        score += 6.0
        reasons.append("人体框左右晃动幅度略高")

    trunk_angle = metrics.get("trunk_angle", 0.0)
    if trunk_angle >= 15.0:
        score += 18.0
        reasons.append("躯干平均倾斜角较大")
    elif trunk_angle >= 8.0:
        score += 9.0
        reasons.append("躯干平均倾斜角略高")

    trunk_angle_var = metrics.get("trunk_angle_var", 0.0)
    if trunk_angle_var >= 10.0:
        score += 16.0
        reasons.append("躯干角波动较大")
    elif trunk_angle_var >= 5.0:
        score += 8.0
        reasons.append("躯干角波动略高")

    cadence_variability = metrics.get("cadence_variability", 0.0)
    if cadence_variability >= 1.0:
        score += 8.0
        reasons.append("步频波动偏高")

    for issue in quality.get("issues", []):
        if "轨迹速度波动异常" not in issue:
            score += 10.0
            reasons.append(issue)

    if not reasons:
        reasons.append("个人步态基线收集中；当前窗口未见明显绝对异常")
    else:
        reasons.insert(0, "个人步态基线收集中；以下为无基线实验诊断，不作为正式个体化结论")

    return {
        "score": round(min(100.0, max(0.0, score)), 1),
        "reasons": reasons,
    }


def _reason_text(spec: MetricSpec, value: float, mean: float, level: str) -> str:
    if spec.direction == "lower":
        return f"{spec.name}低于个人平时范围（{level}）"
    if spec.direction == "higher":
        return f"{spec.name}高于个人平时范围（{level}）"
    return f"{spec.name}偏离个人平时范围（{level}）"


def _default_reasons(baseline_ready: bool, quality: dict[str, Any]) -> list[str]:
    if not quality["usable"]:
        return ["当前窗口数据不可信，暂不做步态风险判断：" + "；".join(quality.get("issues", []))]
    if not baseline_ready:
        return ["个人步态基线收集中，暂不输出强风险结论"]
    return ["未发现明显步态异常"]


def _min_std(key: str) -> float:
    return {
        "cadence": 0.05,
        "cadence_variability": 0.03,
        "stop_go_count": 0.5,
        "center_sway_x": 0.005,
        "center_velocity_var": 0.0005,
        "trunk_angle": 2.0,
        "trunk_angle_var": 1.0,
        "body_angle": 2.0,
        "knee_angle_range": 3.0,
        "left_right_asymmetry": 0.03,
    }.get(key, 1e-3)
