from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = BASE_DIR / "models" / "yolo26x-pose.pt"

KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO Pose features from a video.")
    parser.add_argument("--input", required=True, help="Input video path.")
    parser.add_argument("--output", default="data/features/yolo_pose_features.csv")
    parser.add_argument("--status-output", default=None)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--person-conf", type=float, default=0.45)
    parser.add_argument("--keypoint-conf", type=float, default=0.35)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means no limit.")
    parser.add_argument("--device", default=None, help="Optional ultralytics device, such as cpu or 0.")
    parser.add_argument(
        "--rotate",
        choices=["none", "clockwise", "counterclockwise", "180"],
        default="none",
    )
    parser.add_argument("--crop", default=None, help="Optional crop after rotation: x,y,width,height.")
    return parser.parse_args()


def write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def rotate_frame(frame: np.ndarray, mode: str) -> np.ndarray:
    if mode == "clockwise":
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if mode == "counterclockwise":
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if mode == "180":
        return cv2.rotate(frame, cv2.ROTATE_180)
    return frame


def parse_crop(crop: str | None) -> tuple[int, int, int, int] | None:
    if not crop:
        return None
    parts = [int(part.strip()) for part in crop.split(",")]
    if len(parts) != 4:
        raise ValueError("--crop must be formatted as x,y,width,height")
    x, y, width, height = parts
    if width <= 0 or height <= 0:
        raise ValueError("--crop width and height must be positive")
    return x, y, width, height


def crop_frame(frame: np.ndarray, crop: tuple[int, int, int, int] | None) -> np.ndarray:
    if crop is None:
        return frame
    x, y, width, height = crop
    return frame[y : y + height, x : x + width]


def point(points: np.ndarray, index: int, min_conf: float) -> tuple[float, float] | None:
    x, y, conf = points[index]
    if conf < min_conf:
        return None
    return float(x), float(y)


def average(items: list[tuple[float, float] | None]) -> tuple[float, float] | None:
    valid = [item for item in items if item is not None]
    if not valid:
        return None
    return float(np.mean([item[0] for item in valid])), float(np.mean([item[1] for item in valid]))


def distance(a: tuple[float, float] | None, b: tuple[float, float] | None) -> float | None:
    if a is None or b is None:
        return None
    return float(math.dist(a, b))


def angle_from_vertical(a: tuple[float, float] | None, b: tuple[float, float] | None) -> float | None:
    if a is None or b is None:
        return None
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    if dx == 0 and dy == 0:
        return None
    return abs(float(np.degrees(np.arctan2(dx, dy))))


def select_person(result: Any, person_conf: float) -> tuple[np.ndarray, np.ndarray, float] | None:
    if result.boxes is None or result.keypoints is None:
        return None
    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    keypoints = result.keypoints.data.cpu().numpy()
    candidates = []
    for box, confidence, points in zip(boxes, confidences, keypoints):
        if float(confidence) >= person_conf:
            area = max(float(box[2] - box[0]), 0.0) * max(float(box[3] - box[1]), 0.0)
            candidates.append((area, box, points, float(confidence)))
    if not candidates:
        return None
    _, box, points, confidence = max(candidates, key=lambda item: item[0])
    return box, points, confidence


def select_persons(result: Any, person_conf: float) -> list[dict[str, Any]]:
    """返回画面中所有合格的人(多人监护用)。

    Args:
        result: YOLO predict/track 结果。
        person_conf: 人体置信度阈值。

    Returns:
        按框面积降序排列的列表，每项包含 box / points / confidence / track_id。
        track_id 来自跟踪器（model.track 时有效），无跟踪时恒为 None。
        第一项即面积最大的人（主人物），其余为次要人物。
    """
    if result.boxes is None or result.keypoints is None:
        return []
    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    keypoints = result.keypoints.data.cpu().numpy()
    track_ids = None
    if getattr(result.boxes, "id", None) is not None:
        track_ids = result.boxes.id.cpu().numpy().astype(int)
    persons = []
    for index, (box, confidence, points) in enumerate(zip(boxes, confidences, keypoints)):
        if float(confidence) >= person_conf:
            area = max(float(box[2] - box[0]), 0.0) * max(float(box[3] - box[1]), 0.0)
            persons.append(
                {
                    "box": box,
                    "points": points,
                    "confidence": float(confidence),
                    "track_id": int(track_ids[index]) if track_ids is not None else None,
                    "area": area,
                }
            )
    persons.sort(key=lambda item: item["area"], reverse=True)
    return persons


def build_row(
    frame_index: int,
    fps: float,
    frame_shape: tuple[int, int, int],
    box: np.ndarray | None,
    points: np.ndarray | None,
    person_confidence: float | None,
    keypoint_conf: float,
) -> dict[str, Any]:
    height, width = frame_shape[:2]
    row: dict[str, Any] = {
        "frame_index": frame_index,
        "timestamp_sec": frame_index / fps,
        "frame_width": width,
        "frame_height": height,
        "person_detected": box is not None and points is not None,
        "person_confidence": person_confidence,
    }

    if box is None or points is None:
        for name in KEYPOINT_NAMES:
            row[f"pose_{name}_x"] = np.nan
            row[f"pose_{name}_y"] = np.nan
            row[f"pose_{name}_conf"] = np.nan
        return row

    x1, y1, x2, y2 = [float(value) for value in box]
    bbox_width = max(x2 - x1, 1.0)
    bbox_height = max(y2 - y1, 1.0)
    row.update(
        {
            "bbox_x1": x1,
            "bbox_y1": y1,
            "bbox_x2": x2,
            "bbox_y2": y2,
            "bbox_width": bbox_width,
            "bbox_height": bbox_height,
            "bbox_center_x": (x1 + x2) / 2.0,
            "bbox_center_y": (y1 + y2) / 2.0,
            "bbox_area_ratio": (bbox_width * bbox_height) / max(width * height, 1),
            "bbox_width_height_ratio": bbox_width / bbox_height,
        }
    )

    for index, name in enumerate(KEYPOINT_NAMES):
        x, y, conf = points[index]
        row[f"pose_{name}_x"] = float(x)
        row[f"pose_{name}_y"] = float(y)
        row[f"pose_{name}_conf"] = float(conf)
        row[f"pose_{name}_x_norm"] = float(x) / width if width else np.nan
        row[f"pose_{name}_y_norm"] = float(y) / height if height else np.nan

    left_shoulder = point(points, 5, keypoint_conf)
    right_shoulder = point(points, 6, keypoint_conf)
    left_hip = point(points, 11, keypoint_conf)
    right_hip = point(points, 12, keypoint_conf)
    left_knee = point(points, 13, keypoint_conf)
    right_knee = point(points, 14, keypoint_conf)
    left_ankle = point(points, 15, keypoint_conf)
    right_ankle = point(points, 16, keypoint_conf)

    shoulder_center = average([left_shoulder, right_shoulder])
    hip_center = average([left_hip, right_hip])
    ankle_center = average([left_ankle, right_ankle])
    valid_keypoints = int(np.sum(points[:, 2] >= keypoint_conf))

    row.update(
        {
            "valid_keypoints": valid_keypoints,
            "trunk_angle_from_vertical": angle_from_vertical(shoulder_center, hip_center),
            "body_angle_from_vertical": angle_from_vertical(shoulder_center, ankle_center),
            "shoulder_width": distance(left_shoulder, right_shoulder),
            "hip_width": distance(left_hip, right_hip),
            "left_leg_length": (
                (distance(left_hip, left_knee) or 0.0) + (distance(left_knee, left_ankle) or 0.0)
                if left_hip and left_knee and left_ankle
                else np.nan
            ),
            "right_leg_length": (
                (distance(right_hip, right_knee) or 0.0) + (distance(right_knee, right_ankle) or 0.0)
                if right_hip and right_knee and right_ankle
                else np.nan
            ),
        }
    )
    return row


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    status_path = (
        Path(args.status_output)
        if args.status_output
        else output_path.with_suffix(output_path.suffix + ".status.json")
    )
    status: dict[str, Any] = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "input": str(input_path),
        "requested_output": str(output_path),
        "ok": False,
    }

    try:
        if not input_path.exists():
            raise FileNotFoundError(f"Input video does not exist: {input_path}")
        model_path = Path(args.model)
        if not model_path.exists():
            raise FileNotFoundError(f"YOLO Pose model does not exist: {model_path}")

        crop = parse_crop(args.crop)
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open input video: {input_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        model = YOLO(str(model_path))
        rows: list[dict[str, Any]] = []
        seen = 0
        processed = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if seen % args.frame_step != 0:
                seen += 1
                continue
            frame = crop_frame(rotate_frame(frame, args.rotate), crop)
            predict_kwargs = {"verbose": False, "conf": args.person_conf}
            if args.device is not None:
                predict_kwargs["device"] = args.device
            result = model.predict(frame, **predict_kwargs)[0]
            selected = select_person(result, args.person_conf)
            if selected is None:
                row = build_row(seen, fps, frame.shape, None, None, None, args.keypoint_conf)
            else:
                box, points, confidence = selected
                row = build_row(seen, fps, frame.shape, box, points, confidence, args.keypoint_conf)
            rows.append(row)
            processed += 1
            seen += 1
            if args.max_frames and processed >= args.max_frames:
                break

        cap.release()
        if not rows:
            raise RuntimeError("No frames were processed.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False)
        status.update(
            {
                "ok": True,
                "finished_at": datetime.now().isoformat(timespec="seconds"),
                "output": str(output_path),
                "rows": int(len(df)),
                "columns": list(df.columns),
                "reported_frames": total_frames,
                "frame_step": args.frame_step,
                "max_frames": args.max_frames,
                "rotate": args.rotate,
                "crop": args.crop,
                "detected_rows": int(df["person_detected"].sum()),
            }
        )
        write_status(status_path, status)
        print(f"YOLO Pose features saved: {output_path}")
        print(f"Rows: {len(df)}")
        print(f"Columns: {len(df.columns)}")
        print(f"Detected rows: {status['detected_rows']}")
        return 0
    except Exception as exc:
        status["error"] = str(exc)
        write_status(status_path, status)
        print(f"YOLO Pose export failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
