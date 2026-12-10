from __future__ import annotations

import argparse
from collections import deque
import csv
from email.message import EmailMessage
import os
import smtplib
import subprocess
import sys
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "yolo26x-pose.pt"
EVENT_DIR = BASE_DIR / "events"
STARTUP_ENVIRONMENT_DIR = EVENT_DIR / "startup_environment"
HOME_SAFETY_REPORT_SCRIPT = BASE_DIR / "scripts" / "inference" / "run_home_safety_report.py"
WINDOW_NAME = "Prefall Fall Detection"


class FallState(Enum):
    NORMAL = "normal"
    SUSPECTED = "suspected"
    CONFIRMED = "confirmed"
    ALERTED = "alerted"


@dataclass
class DetectorConfig:
    min_person_confidence: float = 0.45
    min_keypoint_confidence: float = 0.35
    lying_angle_degrees: float = 45.0
    lying_box_ratio: float = 0.95
    strong_lying_angle_degrees: float = 60.0
    strong_lying_box_ratio: float = 1.25
    confirm_seconds: float = 2.0
    missing_person_grace_seconds: float = 2.0
    alert_cooldown_seconds: float = 20.0


@dataclass
class PoseFeatures:
    person_confidence: float
    bbox: tuple[float, float, float, float]
    body_angle: float | None
    box_ratio: float
    center_y: float
    valid_keypoints: int
    is_lying: bool


@dataclass
class DebugFrameRecord:
    frame_index: int
    timestamp_sec: float
    state: FallState
    should_alert: bool
    seconds_until_confirmation: float | None
    missing_person_seconds: float | None
    features: PoseFeatures | None
    center_y_velocity_per_sec: float | None


@dataclass
class EventRecord:
    snapshot: Path
    clip: Path | None


@dataclass
class EmailConfig:
    host: str
    port: int
    username: str
    password: str
    sender: str
    recipient: str

    @classmethod
    def from_env(cls) -> "EmailConfig | None":
        host = os.getenv("PREFALL_SMTP_HOST")
        username = os.getenv("PREFALL_SMTP_USERNAME")
        password = os.getenv("PREFALL_SMTP_PASSWORD")
        recipient = os.getenv("PREFALL_ALERT_EMAIL_TO")
        sender = os.getenv("PREFALL_ALERT_EMAIL_FROM", username or "")
        if not all([host, username, password, sender, recipient]):
            return None
        return cls(
            host=host,
            port=int(os.getenv("PREFALL_SMTP_PORT", "587")),
            username=username,
            password=password,
            sender=sender,
            recipient=recipient,
        )


class FallDetector:
    def __init__(self, config: DetectorConfig):
        self.config = config
        self.state = FallState.NORMAL
        self.suspected_since: float | None = None
        self.missing_since: float | None = None
        self.last_valid_features: PoseFeatures | None = None
        self.last_alert_at = 0.0

    def update(self, features: PoseFeatures | None, now: float) -> tuple[FallState, bool, PoseFeatures | None]:
        if features is None:
            return self._handle_missing_person(now)

        self.missing_since = None
        self.last_valid_features = features

        if not features.is_lying:
            self._reset_if_not_alerted()
            return self.state, False, None

        if self.state == FallState.NORMAL:
            self.state = FallState.SUSPECTED
            self.suspected_since = now
            return self.state, False, None

        if self.state == FallState.SUSPECTED:
            suspected_for = now - (self.suspected_since or now)
            if suspected_for >= self.config.confirm_seconds:
                self.state = FallState.CONFIRMED
                if now - self.last_alert_at >= self.config.alert_cooldown_seconds:
                    self.last_alert_at = now
                    self.state = FallState.ALERTED
                    return self.state, True, features

        return self.state, False, None

    def seconds_until_confirmation(self, now: float) -> float | None:
        if self.state != FallState.SUSPECTED or self.suspected_since is None:
            return None
        remaining = self.config.confirm_seconds - (now - self.suspected_since)
        return max(0.0, remaining)

    def missing_person_seconds(self, now: float) -> float | None:
        if self.missing_since is None:
            return None
        return max(0.0, now - self.missing_since)

    def _reset_if_not_alerted(self) -> None:
        self.state = FallState.NORMAL
        self.suspected_since = None
        self.missing_since = None

    def _handle_missing_person(self, now: float) -> tuple[FallState, bool, PoseFeatures | None]:
        if self.state == FallState.SUSPECTED and self.suspected_since is not None and self.last_valid_features is not None:
            if self.missing_since is None:
                self.missing_since = now
            missing_for = now - self.missing_since
            if missing_for <= self.config.missing_person_grace_seconds:
                suspected_for = now - self.suspected_since
                if suspected_for >= self.config.confirm_seconds and now - self.last_alert_at >= self.config.alert_cooldown_seconds:
                    self.last_alert_at = now
                    self.state = FallState.ALERTED
                    return self.state, True, self.last_valid_features
                return self.state, False, None
        self._reset_if_not_alerted()
        return self.state, False, None


class EventRecorder:
    def __init__(self, event_dir: Path):
        self.event_dir = event_dir
        self.event_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.event_dir / "fall_events.csv"
        if not self.log_path.exists():
            with self.log_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(
                    [
                        "timestamp",
                        "state",
                        "person_confidence",
                        "body_angle",
                        "box_ratio",
                        "valid_keypoints",
                        "snapshot",
                        "clip",
                    ]
                )

    def record(
        self,
        frame: np.ndarray,
        state: FallState,
        features: PoseFeatures,
        clip_frames: Sequence[np.ndarray],
        fps: float,
    ) -> EventRecord:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        snapshot = self.event_dir / f"fall-{stamp}.jpg"
        clip = self.event_dir / f"fall-{stamp}.mp4"
        cv2.imwrite(str(snapshot), frame)
        clip_path = self._write_clip(clip, clip_frames, fps)
        with self.log_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    state.value,
                    f"{features.person_confidence:.3f}",
                    "" if features.body_angle is None else f"{features.body_angle:.1f}",
                    f"{features.box_ratio:.2f}",
                    features.valid_keypoints,
                    str(snapshot),
                    "" if clip_path is None else str(clip_path),
                ]
            )
        return EventRecord(snapshot=snapshot, clip=clip_path)

    def _write_clip(self, clip: Path, frames: Sequence[np.ndarray], fps: float) -> Path | None:
        if not frames:
            return None
        height, width = frames[0].shape[:2]
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), max(fps, 1.0), (width, height))
        if not writer.isOpened():
            return None
        for frame in frames:
            writer.write(frame)
        writer.release()
        return clip


class DebugFrameLogger:
    FIELD_NAMES = [
        "frame_index",
        "timestamp_sec",
        "state",
        "person_detected",
        "should_alert",
        "seconds_until_confirmation",
        "missing_person_seconds",
        "person_confidence",
        "body_angle",
        "box_ratio",
        "center_y",
        "center_y_velocity_per_sec",
        "valid_keypoints",
        "is_lying",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
    ]

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.log_path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=self.FIELD_NAMES)
        self.writer.writeheader()

    def write(self, record: DebugFrameRecord) -> None:
        features = record.features
        row = {
            "frame_index": record.frame_index,
            "timestamp_sec": f"{record.timestamp_sec:.3f}",
            "state": record.state.value,
            "person_detected": features is not None,
            "should_alert": record.should_alert,
            "seconds_until_confirmation": format_float(record.seconds_until_confirmation, 3),
            "missing_person_seconds": format_float(record.missing_person_seconds, 3),
            "person_confidence": "",
            "body_angle": "",
            "box_ratio": "",
            "center_y": "",
            "center_y_velocity_per_sec": format_float(record.center_y_velocity_per_sec, 3),
            "valid_keypoints": "",
            "is_lying": "",
            "bbox_x1": "",
            "bbox_y1": "",
            "bbox_x2": "",
            "bbox_y2": "",
        }
        if features is not None:
            x1, y1, x2, y2 = features.bbox
            row.update(
                {
                    "person_confidence": format_float(features.person_confidence, 3),
                    "body_angle": format_float(features.body_angle, 3),
                    "box_ratio": format_float(features.box_ratio, 3),
                    "center_y": format_float(features.center_y, 3),
                    "valid_keypoints": features.valid_keypoints,
                    "is_lying": features.is_lying,
                    "bbox_x1": format_float(x1, 1),
                    "bbox_y1": format_float(y1, 1),
                    "bbox_x2": format_float(x2, 1),
                    "bbox_y2": format_float(y2, 1),
                }
            )
        self.writer.writerow(row)

    def close(self) -> None:
        self.file.close()

    def __enter__(self) -> "DebugFrameLogger":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


def format_float(value: float | None, digits: int) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def parse_source(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def select_best_person(result, config: DetectorConfig) -> PoseFeatures | None:
    if result.boxes is None or result.keypoints is None:
        return None

    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    keypoints = result.keypoints.data.cpu().numpy()
    candidates: list[PoseFeatures] = []

    for box, confidence, points in zip(boxes, confidences, keypoints):
        if confidence < config.min_person_confidence:
            continue
        features = build_pose_features(points, box, float(confidence), config)
        if features is not None:
            candidates.append(features)

    if not candidates:
        return None

    return max(candidates, key=lambda item: item.person_confidence)


def build_pose_features(
    keypoints: np.ndarray,
    box: Iterable[float],
    person_confidence: float,
    config: DetectorConfig,
) -> PoseFeatures | None:
    # COCO order used by YOLO Pose: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles.
    left_shoulder = point_or_none(keypoints, 5, config)
    right_shoulder = point_or_none(keypoints, 6, config)
    left_hip = point_or_none(keypoints, 11, config)
    right_hip = point_or_none(keypoints, 12, config)
    left_knee = point_or_none(keypoints, 13, config)
    right_knee = point_or_none(keypoints, 14, config)
    left_ankle = point_or_none(keypoints, 15, config)
    right_ankle = point_or_none(keypoints, 16, config)

    trunk_points = [left_shoulder, right_shoulder, left_hip, right_hip]
    valid_trunk_points = [point for point in trunk_points if point is not None]
    if len(valid_trunk_points) < 3:
        return None

    shoulder_center = average_points([left_shoulder, right_shoulder])
    hip_center = average_points([left_hip, right_hip])
    body_angle = angle_from_vertical(shoulder_center, hip_center)

    x1, y1, x2, y2 = [float(value) for value in box]
    width = max(x2 - x1, 1.0)
    height = max(y2 - y1, 1.0)
    box_ratio = width / height
    center_y = (y1 + y2) / 2.0

    stable_points = [
        left_shoulder,
        right_shoulder,
        left_hip,
        right_hip,
        left_knee,
        right_knee,
        left_ankle,
        right_ankle,
    ]
    valid_keypoints = len([point for point in stable_points if point is not None])
    angle_suggests_fall = body_angle is not None and body_angle >= config.lying_angle_degrees
    box_suggests_fall = box_ratio >= config.lying_box_ratio
    strongly_lying = (
        body_angle is not None
        and body_angle >= config.strong_lying_angle_degrees
        and box_ratio >= config.strong_lying_box_ratio
    )
    is_lying = strongly_lying or (angle_suggests_fall and box_suggests_fall)

    return PoseFeatures(
        person_confidence=person_confidence,
        bbox=(x1, y1, x2, y2),
        body_angle=body_angle,
        box_ratio=box_ratio,
        center_y=center_y,
        valid_keypoints=valid_keypoints,
        is_lying=is_lying,
    )


def point_or_none(keypoints: np.ndarray, index: int, config: DetectorConfig) -> tuple[float, float] | None:
    x, y, confidence = keypoints[index]
    if confidence < config.min_keypoint_confidence:
        return None
    return float(x), float(y)


def average_points(points: Iterable[tuple[float, float] | None]) -> tuple[float, float] | None:
    valid = [point for point in points if point is not None]
    if not valid:
        return None
    return float(np.mean([point[0] for point in valid])), float(np.mean([point[1] for point in valid]))


def angle_from_vertical(
    shoulder_center: tuple[float, float] | None,
    hip_center: tuple[float, float] | None,
) -> float | None:
    if shoulder_center is None or hip_center is None:
        return None
    dx = hip_center[0] - shoulder_center[0]
    dy = hip_center[1] - shoulder_center[1]
    if dx == 0 and dy == 0:
        return None
    return abs(float(np.degrees(np.arctan2(dx, dy))))


def draw_overlay(
    frame: np.ndarray,
    features: PoseFeatures | None,
    state: FallState,
    seconds_until_confirmation: float | None,
) -> None:
    color = (0, 180, 0)
    if state == FallState.SUSPECTED:
        color = (0, 200, 255)
    elif state in {FallState.CONFIRMED, FallState.ALERTED}:
        color = (0, 0, 255)

    if features is not None:
        x1, y1, x2, y2 = [int(value) for value in features.bbox]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        angle_text = "n/a" if features.body_angle is None else f"{features.body_angle:.1f}"
        cv2.putText(
            frame,
            f"angle={angle_text} ratio={features.box_ratio:.2f} kp={features.valid_keypoints}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        f"state: {state.value}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )

    if seconds_until_confirmation is not None:
        cv2.putText(
            frame,
            f"confirming in {seconds_until_confirmation:.1f}s",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )

    if state == FallState.ALERTED:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (0, 0, 180), -1)
        cv2.putText(
            frame,
            "ALERT: POSSIBLE FALL DETECTED",
            (20, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )


def play_local_alarm(enabled: bool) -> None:
    if not enabled:
        return
    try:
        import winsound

        for _ in range(3):
            winsound.Beep(1200, 250)
            winsound.Beep(800, 250)
    except Exception:
        print("\a", end="")


def send_email_alert(record: EventRecord, config: EmailConfig | None) -> bool:
    if config is None:
        return False

    message = EmailMessage()
    message["Subject"] = "Prefall alert: possible fall detected"
    message["From"] = config.sender
    message["To"] = config.recipient
    message.set_content(
        "\n".join(
            [
                "Possible fall detected.",
                f"Snapshot: {record.snapshot}",
                f"Clip: {record.clip}" if record.clip else "Clip: not saved",
                "Please check the elderly person's status.",
            ]
        )
    )

    with record.snapshot.open("rb") as file:
        message.add_attachment(file.read(), maintype="image", subtype="jpeg", filename=record.snapshot.name)

    with smtplib.SMTP(config.host, config.port, timeout=15) as server:
        server.starttls()
        server.login(config.username, config.password)
        server.send_message(message)
    return True


def notify_family(record: EventRecord, email_config: EmailConfig | None, local_alarm: bool) -> None:
    play_local_alarm(local_alarm)
    print(f"[ALERT] Possible fall detected. Snapshot saved: {record.snapshot}")
    if record.clip is not None:
        print(f"[ALERT] Event clip saved: {record.clip}")

    if email_config is None:
        print("[ALERT] Email not configured. Set PREFALL_SMTP_* environment variables to enable it.")
        return

    try:
        send_email_alert(record, email_config)
        print("[ALERT] Email notification sent.")
    except Exception as error:
        print(f"[ALERT] Email notification failed: {error}")


def run_startup_environment_report(args: argparse.Namespace) -> Path | None:
    if args.no_startup_environment_report:
        return None
    if not HOME_SAFETY_REPORT_SCRIPT.exists():
        print(f"[STARTUP] Environment report script not found: {HOME_SAFETY_REPORT_SCRIPT}")
        return None

    STARTUP_ENVIRONMENT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    output_path = STARTUP_ENVIRONMENT_DIR / f"startup_environment_{stamp}.csv"
    command = [
        sys.executable,
        str(HOME_SAFETY_REPORT_SCRIPT),
        "--source",
        str(args.source),
        "--output",
        str(output_path),
        "--device",
        args.startup_environment_device,
        "--person-conf",
        str(args.person_conf),
        "--keypoint-conf",
        str(args.keypoint_conf),
        "--frame-step",
        str(args.startup_environment_frame_step),
        "--max-frames",
        str(args.startup_environment_frames),
        "--no-display",
    ]

    print("[STARTUP] Running environment precheck before fall detection...")
    try:
        subprocess.run(
            command,
            cwd=BASE_DIR,
            check=True,
            timeout=args.startup_environment_timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        print("[STARTUP] Environment precheck timed out. Continuing fall detection.")
        return None
    except subprocess.CalledProcessError as error:
        print(f"[STARTUP] Environment precheck failed with exit code {error.returncode}. Continuing fall detection.")
        return None

    summary_path = output_path.with_name(f"{output_path.stem}_summary.txt")
    print(f"[STARTUP] Environment report saved: {summary_path}")
    return summary_path


def run(args: argparse.Namespace) -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"YOLO Pose model not found: {MODEL_PATH}")

    run_startup_environment_report(args)

    model = YOLO(str(MODEL_PATH))
    config = DetectorConfig(
        min_person_confidence=args.person_conf,
        min_keypoint_confidence=args.keypoint_conf,
        lying_angle_degrees=args.lying_angle,
        lying_box_ratio=args.lying_ratio,
        confirm_seconds=args.confirm_seconds,
        missing_person_grace_seconds=args.missing_person_grace_seconds,
        alert_cooldown_seconds=args.cooldown_seconds,
        strong_lying_angle_degrees=args.strong_lying_angle,
        strong_lying_box_ratio=args.strong_lying_ratio,
    )
    detector = FallDetector(config)
    recorder = EventRecorder(EVENT_DIR)
    email_config = EmailConfig.from_env()

    capture = cv2.VideoCapture(parse_source(args.source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    fps = source_fps if source_fps and source_fps > 1 else args.fallback_fps
    clip_frames: deque[np.ndarray] = deque(maxlen=max(1, int(fps * args.clip_seconds)))
    debug_logger = DebugFrameLogger(Path(args.debug_log)) if args.debug_log else None
    frame_index = 0
    previous_center_y: float | None = None
    previous_timestamp_sec: float | None = None

    if not args.no_display:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        if not args.windowed:
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            result = model.predict(frame, verbose=False, conf=args.person_conf)[0]
            annotated = result.plot()
            features = select_best_person(result, config)
            now = time.monotonic()
            timestamp_sec = frame_index / fps
            state, should_alert, alert_features = detector.update(features, now)
            seconds_until_confirmation = detector.seconds_until_confirmation(now)
            missing_person_seconds = detector.missing_person_seconds(now)

            center_y_velocity = None
            if (
                features is not None
                and previous_center_y is not None
                and previous_timestamp_sec is not None
                and timestamp_sec > previous_timestamp_sec
            ):
                center_y_velocity = (features.center_y - previous_center_y) / (timestamp_sec - previous_timestamp_sec)
            if features is not None:
                previous_center_y = features.center_y
                previous_timestamp_sec = timestamp_sec

            if debug_logger is not None:
                debug_logger.write(
                    DebugFrameRecord(
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        state=state,
                        should_alert=should_alert,
                        seconds_until_confirmation=seconds_until_confirmation,
                        missing_person_seconds=missing_person_seconds,
                        features=features,
                        center_y_velocity_per_sec=center_y_velocity,
                    )
                )

            draw_overlay(annotated, features, state, seconds_until_confirmation)
            clip_frames.append(annotated.copy())

            if should_alert and alert_features is not None:
                record = recorder.record(annotated, state, alert_features, list(clip_frames), fps)
                notify_family(record, email_config, not args.no_sound)

            if not args.no_display:
                cv2.imshow(WINDOW_NAME, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in {ord("q"), 27}:
                    break

            frame_index += 1
            if args.max_frames and frame_index >= args.max_frames:
                break
    finally:
        if debug_logger is not None:
            debug_logger.close()

    capture.release()
    if not args.no_display:
        cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Room-camera fall detection MVP using YOLO Pose.")
    parser.add_argument("--source", default="0", help="Camera index or video path. Default: 0")
    parser.add_argument("--person-conf", type=float, default=0.45)
    parser.add_argument("--keypoint-conf", type=float, default=0.35)
    parser.add_argument("--lying-angle", type=float, default=45.0)
    parser.add_argument("--lying-ratio", type=float, default=0.95)
    parser.add_argument("--strong-lying-angle", type=float, default=60.0)
    parser.add_argument("--strong-lying-ratio", type=float, default=1.25)
    parser.add_argument("--confirm-seconds", type=float, default=2.0)
    parser.add_argument(
        "--missing-person-grace-seconds",
        type=float,
        default=2.0,
        help="Keep suspected-fall state for this long when the person is briefly lost after lying is detected.",
    )
    parser.add_argument("--cooldown-seconds", type=float, default=20.0)
    parser.add_argument("--clip-seconds", type=float, default=6.0)
    parser.add_argument("--fallback-fps", type=float, default=20.0)
    parser.add_argument("--debug-log", default="", help="Write per-frame debug decisions to this CSV path.")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames. 0 means no limit.")
    parser.add_argument(
        "--no-startup-environment-report",
        action="store_true",
        help="Skip the environment precheck report before realtime fall detection starts.",
    )
    parser.add_argument(
        "--startup-environment-frames",
        type=int,
        default=20,
        help="Processed sample frames used by the startup environment precheck.",
    )
    parser.add_argument(
        "--startup-environment-frame-step",
        type=int,
        default=10,
        help="Frame sampling step used by the startup environment precheck.",
    )
    parser.add_argument(
        "--startup-environment-device",
        default="cpu",
        help="YOLO device used by the startup environment precheck, such as cpu or 0.",
    )
    parser.add_argument(
        "--startup-environment-timeout-seconds",
        type=float,
        default=180.0,
        help="Maximum seconds to wait for the startup environment precheck.",
    )
    parser.add_argument("--no-sound", action="store_true", help="Disable local sound alarm.")
    parser.add_argument("--no-display", action="store_true", help="Run without opening a display window.")
    parser.add_argument("--windowed", action="store_true", help="Show a normal window instead of fullscreen.")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
