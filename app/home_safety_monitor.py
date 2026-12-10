from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any, Callable

import cv2
import numpy as np


OBJECT_LABEL_ZH = {
    "backpack": "背包",
    "handbag": "手提包",
    "suitcase": "行李箱",
    "bottle": "瓶子",
    "cup": "杯子",
    "bowl": "碗",
    "chair": "椅子",
    "couch": "沙发",
    "potted plant": "盆栽",
    "bed": "床",
    "dining table": "餐桌",
    "tv": "电视",
    "laptop": "笔记本电脑",
    "cell phone": "手机",
    "book": "书",
    "vase": "花瓶",
}

SMALL_OBSTACLE_CLASSES = {"backpack", "handbag", "suitcase", "bottle", "cup", "bowl", "book", "vase"}
FURNITURE_CLASSES = {"chair", "couch", "bed", "dining table", "potted plant"}
IGNORED_OBJECT_CLASSES = {"person"}


@dataclass(frozen=True)
class DetectedObject:
    class_id: int
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def bottom_y(self) -> float:
        return self.y2

    def area_ratio(self, width: int, height: int) -> float:
        area = max(self.x2 - self.x1, 0.0) * max(self.y2 - self.y1, 0.0)
        return area / max(width * height, 1)


@dataclass(frozen=True)
class HomeSafetyThresholds:
    min_brightness: float = 45.0
    max_brightness: float = 215.0
    max_dark_pixel_ratio: float = 0.55
    max_overexposed_pixel_ratio: float = 0.35
    high_floor_edge_density: float = 0.090
    medium_floor_edge_density: float = 0.060
    high_near_feet_edge_density: float = 0.110
    medium_near_feet_edge_density: float = 0.075
    min_person_detection_rate: float = 0.60
    min_bbox_area_ratio: float = 0.025
    edge_margin_ratio: float = 0.06
    high_problem_ratio: float = 0.30
    medium_problem_ratio: float = 0.15
    floor_object_bottom_ratio: float = 0.58
    near_feet_object_distance_ratio: float = 0.24
    high_floor_object_ratio: float = 0.25
    medium_floor_object_ratio: float = 0.10
    high_near_feet_object_ratio: float = 0.20
    medium_near_feet_object_ratio: float = 0.08
    furniture_edge_density: float = 0.075
    furniture_corner_count: int = 8
    near_person_furniture_distance_ratio: float = 0.28
    medium_furniture_edge_ratio: float = 0.08
    high_furniture_edge_ratio: float = 0.20


@dataclass(frozen=True)
class HomeSafetyFrame:
    frame_index: int
    timestamp_sec: float
    person_detected: bool
    bbox_area_ratio: float | None
    person_near_frame_edge: bool
    floor_edge_density: float
    near_feet_edge_density: float | None
    lower_scene_edge_density: float
    brightness: float
    dark_pixel_ratio: float
    overexposed_pixel_ratio: float
    floor_object_count: int
    near_feet_object_count: int
    risk_object_labels: str
    furniture_edge_count: int
    near_person_furniture_edge_count: int
    furniture_edge_labels: str


def parse_yolo_objects(result: Any, confidence_threshold: float) -> list[DetectedObject]:
    if result is None or result.boxes is None:
        return []
    names = getattr(result, "names", {}) or {}
    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    objects: list[DetectedObject] = []
    for box, confidence, class_id in zip(boxes, confidences, class_ids):
        if float(confidence) < confidence_threshold:
            continue
        label = str(names.get(int(class_id), int(class_id)))
        if label in IGNORED_OBJECT_CLASSES:
            continue
        x1, y1, x2, y2 = [float(value) for value in box]
        objects.append(
            DetectedObject(
                class_id=int(class_id),
                label=label,
                confidence=float(confidence),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
        )
    return objects


def analyze_home_safety_frame(
    frame: np.ndarray,
    pose_row: dict[str, Any] | None,
    frame_index: int,
    timestamp_sec: float,
    thresholds: HomeSafetyThresholds,
    objects: list[DetectedObject] | None = None,
) -> HomeSafetyFrame:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    dark_pixel_ratio = float((gray < 30).mean())
    overexposed_pixel_ratio = float((gray > 245).mean())
    edges = cv2.Canny(gray, 80, 160)
    height, width = gray.shape[:2]
    floor_y = int(height * 0.58)
    floor_edges = edges[floor_y:height, :]
    floor_edge_density = float((floor_edges > 0).mean()) if floor_edges.size else 0.0
    lower_edges = edges[int(height * 0.40) : height, :]
    lower_scene_edge_density = float((lower_edges > 0).mean()) if lower_edges.size else 0.0

    person_detected = bool(pose_row.get("person_detected")) if pose_row else False
    bbox_area_ratio = _optional_float(pose_row.get("bbox_area_ratio")) if pose_row else None
    person_near_frame_edge = _person_near_edge(pose_row, width, height, thresholds.edge_margin_ratio)
    near_feet_edge_density = _near_feet_edge_density(edges, pose_row, width, height)

    objects = objects or []
    foot_center = _foot_center(pose_row)
    person_center = _person_center(pose_row)
    floor_objects = [item for item in objects if _is_floor_level_object(item, width, height, thresholds)]
    near_feet_objects = [
        item
        for item in floor_objects
        if foot_center is not None and _is_near_point(item, foot_center, width, height, thresholds.near_feet_object_distance_ratio)
    ]
    furniture_edge_objects = [
        item
        for item in objects
        if _has_prominent_furniture_edges(gray, edges, item, width, height, thresholds)
    ]
    near_person_furniture_edges = [
        item
        for item in furniture_edge_objects
        if person_center is not None
        and _is_near_point(item, person_center, width, height, thresholds.near_person_furniture_distance_ratio)
    ]
    risk_labels = sorted({OBJECT_LABEL_ZH.get(item.label, item.label) for item in floor_objects})
    furniture_edge_labels = sorted({OBJECT_LABEL_ZH.get(item.label, item.label) for item in furniture_edge_objects})

    return HomeSafetyFrame(
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
        person_detected=person_detected,
        bbox_area_ratio=bbox_area_ratio,
        person_near_frame_edge=person_near_frame_edge,
        floor_edge_density=floor_edge_density,
        near_feet_edge_density=near_feet_edge_density,
        lower_scene_edge_density=lower_scene_edge_density,
        brightness=brightness,
        dark_pixel_ratio=dark_pixel_ratio,
        overexposed_pixel_ratio=overexposed_pixel_ratio,
        floor_object_count=len(floor_objects),
        near_feet_object_count=len(near_feet_objects),
        risk_object_labels=";".join(risk_labels),
        furniture_edge_count=len(furniture_edge_objects),
        near_person_furniture_edge_count=len(near_person_furniture_edges),
        furniture_edge_labels=";".join(furniture_edge_labels),
    )


def summarize_home_safety(
    frames: list[HomeSafetyFrame],
    thresholds: HomeSafetyThresholds,
) -> dict[str, Any]:
    if not frames:
        return {
            "risk_level": "unknown",
            "risk_level_text": "无法判断",
            "risk_score": 0,
            "can_assess": False,
            "risk_items": ["没有处理到任何视频帧"],
            "suggestions": ["确认视频流是否能正常读取"],
        }

    detected_frames = [frame for frame in frames if frame.person_detected]
    near_feet_values = [frame.near_feet_edge_density for frame in frames if frame.near_feet_edge_density is not None]
    bbox_values = [frame.bbox_area_ratio for frame in detected_frames if frame.bbox_area_ratio is not None]
    all_labels = _collect_labels(frame.risk_object_labels for frame in frames)
    furniture_labels = _collect_labels(frame.furniture_edge_labels for frame in frames)
    metrics = {
        "frames": len(frames),
        "duration_sec": max(frame.timestamp_sec for frame in frames),
        "person_detection_rate": len(detected_frames) / len(frames),
        "avg_bbox_area_ratio": mean(bbox_values) if bbox_values else 0.0,
        "avg_floor_edge_density": mean(frame.floor_edge_density for frame in frames),
        "avg_lower_scene_edge_density": mean(frame.lower_scene_edge_density for frame in frames),
        "avg_near_feet_edge_density": mean(near_feet_values) if near_feet_values else 0.0,
        "avg_brightness": mean(frame.brightness for frame in frames),
        "avg_dark_pixel_ratio": mean(frame.dark_pixel_ratio for frame in frames),
        "avg_overexposed_pixel_ratio": mean(frame.overexposed_pixel_ratio for frame in frames),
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
        "high_floor_edge_frame_ratio": _frame_ratio(
            frames,
            lambda frame: frame.floor_edge_density >= thresholds.high_floor_edge_density,
        ),
        "medium_floor_edge_frame_ratio": _frame_ratio(
            frames,
            lambda frame: frame.floor_edge_density >= thresholds.medium_floor_edge_density,
        ),
        "high_near_feet_edge_frame_ratio": _frame_ratio(
            [frame for frame in frames if frame.near_feet_edge_density is not None],
            lambda frame: (frame.near_feet_edge_density or 0.0) >= thresholds.high_near_feet_edge_density,
        ),
        "medium_near_feet_edge_frame_ratio": _frame_ratio(
            [frame for frame in frames if frame.near_feet_edge_density is not None],
            lambda frame: (frame.near_feet_edge_density or 0.0) >= thresholds.medium_near_feet_edge_density,
        ),
        "person_near_edge_frame_ratio": _frame_ratio(frames, lambda frame: frame.person_near_frame_edge),
        "floor_object_frame_ratio": _frame_ratio(frames, lambda frame: frame.floor_object_count > 0),
        "near_feet_object_frame_ratio": _frame_ratio(frames, lambda frame: frame.near_feet_object_count > 0),
        "furniture_edge_frame_ratio": _frame_ratio(frames, lambda frame: frame.furniture_edge_count > 0),
        "near_person_furniture_edge_frame_ratio": _frame_ratio(
            frames,
            lambda frame: frame.near_person_furniture_edge_count > 0,
        ),
        "avg_floor_object_count": mean(frame.floor_object_count for frame in frames),
        "avg_near_feet_object_count": mean(frame.near_feet_object_count for frame in frames),
        "avg_furniture_edge_count": mean(frame.furniture_edge_count for frame in frames),
        "avg_near_person_furniture_edge_count": mean(frame.near_person_furniture_edge_count for frame in frames),
        "risk_object_labels": all_labels,
        "furniture_edge_labels": furniture_labels,
    }

    risk_score = 0
    risk_items: list[str] = []
    suggestions: list[str] = []

    risk_score += _score_from_ratio(metrics["high_floor_edge_frame_ratio"], 24, thresholds)
    risk_score += _score_from_ratio(metrics["high_near_feet_edge_frame_ratio"], 24, thresholds)
    risk_score += _score_from_object_ratio(metrics["floor_object_frame_ratio"], 18, thresholds)
    risk_score += _score_from_near_feet_object_ratio(metrics["near_feet_object_frame_ratio"], 20, thresholds)
    risk_score += _score_from_furniture_edge_ratio(metrics["near_person_furniture_edge_frame_ratio"], 22, thresholds)

    if metrics["person_detection_rate"] < thresholds.min_person_detection_rate:
        risk_score += 18
        risk_items.append("人体检测不稳定，无法可靠评估老人周围环境")
        suggestions.append("调整摄像头位置，让老人主要活动区域稳定出现在画面中")

    if metrics["dark_frame_ratio"] >= thresholds.medium_problem_ratio:
        risk_score += 14
        risk_items.append("画面偏暗，可能影响跌倒和障碍物判断")
        suggestions.append("增加房间照明，夜间尽量打开稳定光源")

    if metrics["overexposed_frame_ratio"] >= thresholds.medium_problem_ratio:
        risk_score += 10
        risk_items.append("画面局部过亮，可能影响人体和物体识别")
        suggestions.append("调整摄像头朝向，避免正对窗户、强灯或反光区域")

    if detected_frames and metrics["avg_bbox_area_ratio"] < thresholds.min_bbox_area_ratio:
        risk_score += 12
        risk_items.append("人体在画面中偏小，脚边环境细节可能看不清")
        suggestions.append("让摄像头更靠近重点活动区域，或提高视频分辨率")

    if metrics["high_floor_edge_frame_ratio"] >= thresholds.medium_problem_ratio:
        risk_items.append("地面区域边缘或纹理较复杂，可能存在杂物、家具边缘或通道阻挡")
        suggestions.append("人工检查地面通道，移开地面杂物、电线、低矮物品和松散地毯")

    if metrics["high_near_feet_edge_frame_ratio"] >= thresholds.medium_problem_ratio:
        risk_items.append("脚边区域边缘较复杂，可能存在靠近行走路径的障碍物")
        suggestions.append("重点检查老人脚边和常走路线，保证行走路径清空")

    if metrics["floor_object_frame_ratio"] >= thresholds.medium_floor_object_ratio:
        labels = "、".join(all_labels) if all_labels else "可见物体"
        risk_items.append(f"地面或下半画面检测到较多可见物体：{labels}")
        suggestions.append("检查这些物体是否占用通道或靠近老人脚边，必要时移开")

    if metrics["near_feet_object_frame_ratio"] >= thresholds.medium_near_feet_object_ratio:
        risk_items.append("有可见物体靠近老人脚边，可能增加绊倒或碰撞风险")
        suggestions.append("优先清理老人脚边附近的背包、瓶杯、椅脚、盆栽等物体")

    if metrics["near_person_furniture_edge_frame_ratio"] >= thresholds.medium_furniture_edge_ratio:
        labels = "、".join(furniture_labels) if furniture_labels else "家具"
        risk_items.append(f"老人活动区域附近检测到硬边/角点较明显的家具：{labels}")
        suggestions.append("人工检查桌角、椅角、床沿、柜边等位置，必要时调整家具位置或加装防撞护角")

    risk_score = min(100, int(round(risk_score)))
    if risk_score >= 60:
        risk_level = "high"
        risk_level_text = "高风险"
    elif risk_score >= 30:
        risk_level = "medium"
        risk_level_text = "中风险"
    else:
        risk_level = "low"
        risk_level_text = "低风险"

    if not risk_items:
        risk_items.append("未发现明显环境风险线索")
        suggestions.append("当前画面未发现明显地面风险，但仍建议人工确认通道是否整洁")

    return {
        "risk_level": risk_level,
        "risk_level_text": risk_level_text,
        "risk_score": risk_score,
        "can_assess": metrics["person_detection_rate"] >= thresholds.min_person_detection_rate,
        "metrics": metrics,
        "risk_items": risk_items,
        "suggestions": suggestions,
    }


def _near_feet_edge_density(edges: np.ndarray, pose_row: dict[str, Any] | None, width: int, height: int) -> float | None:
    foot_center = _foot_center(pose_row)
    if foot_center is None:
        return None
    center_x, center_y = foot_center
    box_w = max(80, int(width * 0.16))
    box_h = max(80, int(height * 0.18))
    x1 = max(0, int(round(center_x)) - box_w // 2)
    x2 = min(width, int(round(center_x)) + box_w // 2)
    y1 = max(0, int(round(center_y)) - box_h // 3)
    y2 = min(height, int(round(center_y)) + box_h)
    region = edges[y1:y2, x1:x2]
    if region.size == 0:
        return None
    return float((region > 0).mean())


def _foot_center(pose_row: dict[str, Any] | None) -> tuple[float, float] | None:
    if not pose_row or not pose_row.get("person_detected"):
        return None
    foot_points = []
    for name in ["left_ankle", "right_ankle"]:
        conf = _optional_float(pose_row.get(f"pose_{name}_conf")) or 0.0
        x = _optional_float(pose_row.get(f"pose_{name}_x"))
        y = _optional_float(pose_row.get(f"pose_{name}_y"))
        if conf >= 0.25 and x is not None and y is not None:
            foot_points.append((x, y))
    if not foot_points:
        return None
    return mean(point[0] for point in foot_points), mean(point[1] for point in foot_points)


def _person_center(pose_row: dict[str, Any] | None) -> tuple[float, float] | None:
    if not pose_row or not pose_row.get("person_detected"):
        return None
    x = _optional_float(pose_row.get("bbox_center_x"))
    y = _optional_float(pose_row.get("bbox_center_y"))
    if x is None or y is None:
        return None
    return x, y


def _is_floor_level_object(
    item: DetectedObject,
    width: int,
    height: int,
    thresholds: HomeSafetyThresholds,
) -> bool:
    if item.label not in SMALL_OBSTACLE_CLASSES and item.label not in FURNITURE_CLASSES:
        return False
    if item.area_ratio(width, height) < 0.0015:
        return False
    return bool(item.bottom_y >= height * thresholds.floor_object_bottom_ratio)


def _has_prominent_furniture_edges(
    gray: np.ndarray,
    edges: np.ndarray,
    item: DetectedObject,
    width: int,
    height: int,
    thresholds: HomeSafetyThresholds,
) -> bool:
    if item.label not in FURNITURE_CLASSES:
        return False
    if item.area_ratio(width, height) < 0.004:
        return False
    x1, y1, x2, y2 = _clamped_box(item, width, height, padding_ratio=0.03)
    roi_edges = edges[y1:y2, x1:x2]
    roi_gray = gray[y1:y2, x1:x2]
    if roi_edges.size == 0 or roi_gray.size == 0:
        return False
    edge_density = float((roi_edges > 0).mean())
    corners = cv2.goodFeaturesToTrack(
        roi_gray,
        maxCorners=40,
        qualityLevel=0.03,
        minDistance=8,
        blockSize=5,
    )
    corner_count = 0 if corners is None else int(len(corners))
    return bool(edge_density >= thresholds.furniture_edge_density and corner_count >= thresholds.furniture_corner_count)


def _clamped_box(
    item: DetectedObject,
    width: int,
    height: int,
    padding_ratio: float,
) -> tuple[int, int, int, int]:
    pad_x = int((item.x2 - item.x1) * padding_ratio)
    pad_y = int((item.y2 - item.y1) * padding_ratio)
    x1 = max(0, int(round(item.x1)) - pad_x)
    y1 = max(0, int(round(item.y1)) - pad_y)
    x2 = min(width, int(round(item.x2)) + pad_x)
    y2 = min(height, int(round(item.y2)) + pad_y)
    return x1, y1, x2, y2


def _is_near_point(
    item: DetectedObject,
    point: tuple[float, float],
    width: int,
    height: int,
    distance_ratio: float,
) -> bool:
    dx = (item.center_x - point[0]) / max(width, 1)
    dy = (item.center_y - point[1]) / max(height, 1)
    return bool((dx * dx + dy * dy) ** 0.5 <= distance_ratio)


def _person_near_edge(
    pose_row: dict[str, Any] | None,
    width: int,
    height: int,
    margin_ratio: float,
) -> bool:
    if not pose_row or not pose_row.get("person_detected"):
        return False
    x1 = _optional_float(pose_row.get("bbox_x1"))
    y1 = _optional_float(pose_row.get("bbox_y1"))
    x2 = _optional_float(pose_row.get("bbox_x2"))
    y2 = _optional_float(pose_row.get("bbox_y2"))
    if None in {x1, y1, x2, y2}:
        return False
    margin_x = width * margin_ratio
    margin_y = height * margin_ratio
    return bool(x1 <= margin_x or y1 <= margin_y or x2 >= width - margin_x or y2 >= height - margin_y)


def _collect_labels(label_groups: Any) -> list[str]:
    return sorted({label for group in label_groups for label in str(group).split(";") if label})


def _frame_ratio(frames: list[HomeSafetyFrame], predicate: Callable[[HomeSafetyFrame], bool]) -> float:
    if not frames:
        return 0.0
    return sum(1 for frame in frames if predicate(frame)) / len(frames)


def _score_from_ratio(ratio: float, max_score: int, thresholds: HomeSafetyThresholds) -> float:
    if ratio <= thresholds.medium_problem_ratio:
        return 0.0
    if ratio >= thresholds.high_problem_ratio:
        return float(max_score)
    span = thresholds.high_problem_ratio - thresholds.medium_problem_ratio
    return (ratio - thresholds.medium_problem_ratio) / span * max_score


def _score_from_object_ratio(ratio: float, max_score: int, thresholds: HomeSafetyThresholds) -> float:
    if ratio <= thresholds.medium_floor_object_ratio:
        return 0.0
    if ratio >= thresholds.high_floor_object_ratio:
        return float(max_score)
    span = thresholds.high_floor_object_ratio - thresholds.medium_floor_object_ratio
    return (ratio - thresholds.medium_floor_object_ratio) / span * max_score


def _score_from_near_feet_object_ratio(ratio: float, max_score: int, thresholds: HomeSafetyThresholds) -> float:
    if ratio <= thresholds.medium_near_feet_object_ratio:
        return 0.0
    if ratio >= thresholds.high_near_feet_object_ratio:
        return float(max_score)
    span = thresholds.high_near_feet_object_ratio - thresholds.medium_near_feet_object_ratio
    return (ratio - thresholds.medium_near_feet_object_ratio) / span * max_score


def _score_from_furniture_edge_ratio(ratio: float, max_score: int, thresholds: HomeSafetyThresholds) -> float:
    if ratio <= thresholds.medium_furniture_edge_ratio:
        return 0.0
    if ratio >= thresholds.high_furniture_edge_ratio:
        return float(max_score)
    span = thresholds.high_furniture_edge_ratio - thresholds.medium_furniture_edge_ratio
    return (ratio - thresholds.medium_furniture_edge_ratio) / span * max_score


def _optional_float(value: Any) -> float | None:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None
