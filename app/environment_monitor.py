from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class EnvironmentThresholds:
    min_brightness: float = 45.0
    max_brightness: float = 215.0
    max_dark_pixel_ratio: float = 0.55
    max_overexposed_pixel_ratio: float = 0.35
    min_blur_score: float = 80.0
    min_person_detection_rate: float = 0.60
    min_bbox_area_ratio: float = 0.025
    min_valid_keypoints: float = 8.0
    max_problem_ratio: float = 0.30


@dataclass(frozen=True)
class EnvironmentFrame:
    frame_index: int
    timestamp_sec: float
    brightness: float
    dark_pixel_ratio: float
    overexposed_pixel_ratio: float
    blur_score: float
    person_detected: bool
    person_confidence: float | None
    bbox_area_ratio: float | None
    valid_keypoints: int | None


def analyze_frame(frame: np.ndarray, pose_row: dict[str, Any] | None, frame_index: int, timestamp_sec: float) -> EnvironmentFrame:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    dark_pixel_ratio = float((gray < 30).mean())
    overexposed_pixel_ratio = float((gray > 245).mean())
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    person_detected = bool(pose_row.get("person_detected")) if pose_row else False
    person_confidence = _optional_float(pose_row.get("person_confidence")) if pose_row else None
    bbox_area_ratio = _optional_float(pose_row.get("bbox_area_ratio")) if pose_row else None
    valid_keypoints = _optional_int(pose_row.get("valid_keypoints")) if pose_row else None

    return EnvironmentFrame(
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
        brightness=brightness,
        dark_pixel_ratio=dark_pixel_ratio,
        overexposed_pixel_ratio=overexposed_pixel_ratio,
        blur_score=blur_score,
        person_detected=person_detected,
        person_confidence=person_confidence,
        bbox_area_ratio=bbox_area_ratio,
        valid_keypoints=valid_keypoints,
    )


def summarize_environment(
    frames: list[EnvironmentFrame],
    thresholds: EnvironmentThresholds,
) -> dict[str, Any]:
    if not frames:
        return {
            "status": "bad",
            "status_text": "不可用",
            "issues": ["没有处理到任何视频帧"],
            "suggestions": ["确认摄像头或视频路径是否正确"],
        }

    brightness_values = [frame.brightness for frame in frames]
    dark_ratios = [frame.dark_pixel_ratio for frame in frames]
    overexposed_ratios = [frame.overexposed_pixel_ratio for frame in frames]
    blur_scores = [frame.blur_score for frame in frames]
    detected_frames = [frame for frame in frames if frame.person_detected]
    person_detection_rate = len(detected_frames) / len(frames)
    bbox_values = [frame.bbox_area_ratio for frame in detected_frames if frame.bbox_area_ratio is not None]
    keypoint_values = [frame.valid_keypoints for frame in detected_frames if frame.valid_keypoints is not None]

    metrics = {
        "frames": len(frames),
        "duration_sec": max(frame.timestamp_sec for frame in frames) if frames else 0.0,
        "avg_brightness": mean(brightness_values),
        "avg_dark_pixel_ratio": mean(dark_ratios),
        "avg_overexposed_pixel_ratio": mean(overexposed_ratios),
        "avg_blur_score": mean(blur_scores),
        "person_detection_rate": person_detection_rate,
        "avg_bbox_area_ratio": mean(bbox_values) if bbox_values else 0.0,
        "avg_valid_keypoints": mean(keypoint_values) if keypoint_values else 0.0,
        "dark_frame_ratio": _frame_ratio(
            frames,
            lambda frame: frame.brightness < thresholds.min_brightness
            or frame.dark_pixel_ratio > thresholds.max_dark_pixel_ratio,
        ),
        "overexposed_frame_ratio": _frame_ratio(
            frames,
            lambda frame: frame.brightness > thresholds.max_brightness
            or frame.overexposed_pixel_ratio > thresholds.max_overexposed_pixel_ratio,
        ),
        "blurred_frame_ratio": _frame_ratio(frames, lambda frame: frame.blur_score < thresholds.min_blur_score),
        "no_person_frame_ratio": _frame_ratio(frames, lambda frame: not frame.person_detected),
        "small_person_frame_ratio": _frame_ratio(
            detected_frames,
            lambda frame: (frame.bbox_area_ratio or 0.0) < thresholds.min_bbox_area_ratio,
        ),
        "low_keypoint_frame_ratio": _frame_ratio(
            detected_frames,
            lambda frame: (frame.valid_keypoints or 0) < thresholds.min_valid_keypoints,
        ),
    }

    issues: list[str] = []
    suggestions: list[str] = []
    issue_details: list[dict[str, Any]] = []
    if metrics["avg_brightness"] < thresholds.min_brightness or metrics["avg_dark_pixel_ratio"] > thresholds.max_dark_pixel_ratio:
        issues.append("画面偏暗")
        suggestions.append("增加房间光照，避免夜间只依赖很弱的灯光")
        issue_details.append(_issue_detail("画面偏暗", "high", metrics["dark_frame_ratio"]))
    if metrics["avg_brightness"] > thresholds.max_brightness or metrics["avg_overexposed_pixel_ratio"] > thresholds.max_overexposed_pixel_ratio:
        issues.append("画面过曝")
        suggestions.append("调整摄像头朝向，避免正对强光或窗户")
        issue_details.append(_issue_detail("画面过曝", "high", metrics["overexposed_frame_ratio"]))
    if metrics["avg_blur_score"] < thresholds.min_blur_score:
        issues.append("画面偏模糊")
        suggestions.append("清洁镜头，固定摄像头，检查视频分辨率和对焦")
        issue_details.append(_issue_detail("画面偏模糊", "medium", metrics["blurred_frame_ratio"]))
    if metrics["person_detection_rate"] < thresholds.min_person_detection_rate:
        issues.append("人体检测不稳定")
        suggestions.append("调整摄像头位置，尽量让老人活动区域完整进入画面")
        issue_details.append(_issue_detail("人体检测不稳定", "high", metrics["no_person_frame_ratio"]))
    if detected_frames and metrics["avg_bbox_area_ratio"] < thresholds.min_bbox_area_ratio:
        issues.append("人体在画面中偏小")
        suggestions.append("让摄像头更靠近重点活动区域，或提高视频分辨率")
        issue_details.append(_issue_detail("人体在画面中偏小", "medium", metrics["small_person_frame_ratio"]))
    if detected_frames and metrics["avg_valid_keypoints"] < thresholds.min_valid_keypoints:
        issues.append("骨骼关键点不完整")
        suggestions.append("减少遮挡，尽量拍到全身，避免只拍到上半身")
        issue_details.append(_issue_detail("骨骼关键点不完整", "medium", metrics["low_keypoint_frame_ratio"]))

    quality_score = _quality_score(metrics, thresholds, issue_details)
    can_run_fall_detection = quality_score >= 70 and metrics["person_detection_rate"] >= thresholds.min_person_detection_rate

    if not issues:
        status = "good"
        status_text = "适合检测"
        suggestions.append("当前画面质量可以作为跌倒检测测试输入")
    elif quality_score >= 70:
        status = "warning"
        status_text = "勉强可用"
    else:
        status = "bad"
        status_text = "不适合检测"

    return {
        "status": status,
        "status_text": status_text,
        "quality_score": quality_score,
        "can_run_fall_detection": can_run_fall_detection,
        "metrics": metrics,
        "issues": issues,
        "issue_details": issue_details,
        "suggestions": suggestions,
    }


def _frame_ratio(frames: list[EnvironmentFrame], predicate: Any) -> float:
    if not frames:
        return 0.0
    return sum(1 for frame in frames if predicate(frame)) / len(frames)


def _issue_detail(name: str, severity: str, frame_ratio: float) -> dict[str, Any]:
    return {
        "name": name,
        "severity": severity,
        "frame_ratio": frame_ratio,
    }


def _quality_score(
    metrics: dict[str, float],
    thresholds: EnvironmentThresholds,
    issue_details: list[dict[str, Any]],
) -> int:
    score = 100.0
    score -= max(0.0, thresholds.min_person_detection_rate - metrics["person_detection_rate"]) * 80.0
    score -= max(0.0, thresholds.min_bbox_area_ratio - metrics["avg_bbox_area_ratio"]) / thresholds.min_bbox_area_ratio * 18.0
    score -= max(0.0, thresholds.min_valid_keypoints - metrics["avg_valid_keypoints"]) / thresholds.min_valid_keypoints * 18.0
    score -= min(metrics["dark_frame_ratio"], 1.0) * 18.0
    score -= min(metrics["overexposed_frame_ratio"], 1.0) * 14.0
    score -= min(metrics["blurred_frame_ratio"], 1.0) * 14.0
    for issue in issue_details:
        if issue["severity"] == "high" and issue["frame_ratio"] > thresholds.max_problem_ratio:
            score -= 10.0
        elif issue["severity"] == "medium" and issue["frame_ratio"] > thresholds.max_problem_ratio:
            score -= 6.0
    return int(round(min(100.0, max(0.0, score))))


def _optional_float(value: Any) -> float | None:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> int | None:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None
