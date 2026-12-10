# -*- coding: utf-8 -*-
"""Unified PreFall service launcher.

Runs the full realtime pipeline:
- fall detection and alert video clips;
- fall-risk prediction;
- DRI / behavior aggregation;
- environment report generation into JSONL files.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "app"))
sys.path.insert(0, str(BASE_DIR / "psychological" / "MPDD-main"))

from behavior_monitor import BehaviorConfig  # noqa: E402
from fall_alert_service import AlertConfig, FallAlertService  # noqa: E402
from fall_risk_predictor import FallRiskConfig  # noqa: E402


def _env_first(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def _env_int(*names: str, default: int) -> int:
    value = _env_first(*names)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(*names: str, default: float) -> float:
    value = _env_first(*names)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_bool(*names: str, default: bool = False) -> bool:
    value = _env_first(*names)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _redact_source(source: str | int | None) -> str:
    if source is None:
        return "<not configured>"
    text = str(source)
    if "://" not in text or "@" not in text:
        return text
    scheme, rest = text.split("://", 1)
    return f"{scheme}://***@{rest.split('@', 1)[1]}"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PreFall realtime fall detection and risk service")
    ap.add_argument("--source", default=None, help="Video path, camera index, RTSP/RTMP/HTTP stream. Falls back to env vars.")
    ap.add_argument("--audio", default=None, help="Optional separate audio source. Falls back to env vars.")
    ap.add_argument("--report-port", type=int, default=None, help="Report/API port. 0 disables the built-in report server.")
    ap.add_argument("--report-dir", default=None, help="JSONL report output directory.")
    ap.add_argument("--event-dir", default=None, help="Fall snapshots and review-video output directory.")
    ap.add_argument("--no-mental", action="store_true", default=None, help="Disable psychological auxiliary module.")
    ap.add_argument("--no-fall-risk", action="store_true", default=None, help="Disable fall-risk prediction.")
    ap.add_argument("--no-speech-interaction", action="store_true", default=None, help="Disable DRI speech-interaction audio sampling.")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--yolo-device", default=None)
    ap.add_argument("--disable-motion-gate", action="store_true", default=None)
    ap.add_argument("--frame-step", type=int, default=None)
    ap.add_argument("--max-frames", type=int, default=None, help="Debug only. 0 means unlimited.")
    ap.add_argument("--env-report", action="store_true", help="Print environment report summary when generated.")
    ap.add_argument("--fall-risk-min-baseline-windows", type=int, default=None)
    ap.add_argument("--fall-risk-window-seconds", type=float, default=None)
    ap.add_argument("--fall-risk-min-window-frames", type=int, default=None)
    ap.add_argument("--behavior-aggregate-seconds", type=float, default=None)
    ap.add_argument("--dri-baseline-min-days", type=int, default=None)
    return ap


def main() -> None:
    args = build_parser().parse_args()

    source = args.source or _env_first(
        "PREFALL_VIDEO_SOURCE",
        "PREFALL_SOURCE",
        "VIDEO_SOURCE",
        "CAMERA_SOURCE",
        "STREAM_URL",
        "RTSP_URL",
        "RTMP_URL",
    )
    if source is None:
        raise SystemExit("Missing video source. Pass --source or set PREFALL_VIDEO_SOURCE / STREAM_URL / RTSP_URL.")

    audio_source = args.audio or _env_first("PREFALL_AUDIO_SOURCE", "AUDIO_SOURCE", "AUDIO_STREAM_URL")
    report_port = args.report_port if args.report_port is not None else _env_int("PREFALL_REPORT_PORT", "REPORT_PORT", "PORT", default=8000)
    threshold = args.threshold if args.threshold is not None else _env_float("PREFALL_FALL_THRESHOLD", "FALL_THRESHOLD", default=0.85)
    device = args.device or _env_first("PREFALL_DEVICE", "DEVICE", default="auto")
    yolo_device = args.yolo_device or _env_first("PREFALL_YOLO_DEVICE", "YOLO_DEVICE")
    max_frames = args.max_frames if args.max_frames is not None else _env_int("PREFALL_MAX_FRAMES", "MAX_FRAMES", default=0)
    frame_step = args.frame_step if args.frame_step is not None else _env_int("PREFALL_FRAME_STEP", "FRAME_STEP", default=1)
    no_mental = args.no_mental if args.no_mental is not None else _env_bool("PREFALL_NO_MENTAL", "NO_MENTAL", default=False)
    no_fall_risk = args.no_fall_risk if args.no_fall_risk is not None else _env_bool("PREFALL_NO_FALL_RISK", "NO_FALL_RISK", default=False)
    no_speech = args.no_speech_interaction if args.no_speech_interaction is not None else _env_bool(
        "PREFALL_NO_SPEECH_INTERACTION", "NO_SPEECH_INTERACTION", default=False
    )
    disable_motion_gate = args.disable_motion_gate if args.disable_motion_gate is not None else _env_bool(
        "PREFALL_DISABLE_MOTION_GATE", "DISABLE_MOTION_GATE", default=False
    )
    fall_risk_min_baseline_windows = args.fall_risk_min_baseline_windows if args.fall_risk_min_baseline_windows is not None else _env_int(
        "PREFALL_FALL_RISK_MIN_BASELINE_WINDOWS", "FALL_RISK_MIN_BASELINE_WINDOWS", default=20
    )
    fall_risk_window_seconds = args.fall_risk_window_seconds if args.fall_risk_window_seconds is not None else _env_float(
        "PREFALL_FALL_RISK_WINDOW_SECONDS", "FALL_RISK_WINDOW_SECONDS", default=60.0
    )
    fall_risk_min_window_frames = args.fall_risk_min_window_frames if args.fall_risk_min_window_frames is not None else _env_int(
        "PREFALL_FALL_RISK_MIN_WINDOW_FRAMES", "FALL_RISK_MIN_WINDOW_FRAMES", default=20
    )
    behavior_aggregate_seconds = args.behavior_aggregate_seconds if args.behavior_aggregate_seconds is not None else _env_float(
        "PREFALL_BEHAVIOR_AGGREGATE_SECONDS", "BEHAVIOR_AGGREGATE_SECONDS", default=300.0
    )
    dri_baseline_min_days = args.dri_baseline_min_days if args.dri_baseline_min_days is not None else _env_int(
        "PREFALL_DRI_BASELINE_MIN_DAYS", "DRI_BASELINE_MIN_DAYS", default=7
    )
    report_dir = Path(args.report_dir or _env_first("PREFALL_REPORT_DIR", "REPORT_DIR", default=str(BASE_DIR / "data" / "reports")))
    event_dir = Path(args.event_dir or _env_first("PREFALL_EVENT_DIR", "EVENT_DIR", default=str(BASE_DIR / "events")))

    mental_assessor = None
    mental_visual_assessor = None
    if not no_mental:
        mental_model = BASE_DIR / "models" / "mental_risk_best.pth"
        visual_model = BASE_DIR / "models" / "mental_risk_visual_best.pth"
        if mental_model.exists():
            from infer import MentalRiskAssessor

            mental_assessor = MentalRiskAssessor(model_path=mental_model, threshold=0.40, device="cpu")
            print(f"[RUN] Psychological auxiliary model loaded: {mental_model.name}")
            if visual_model.exists():
                mental_visual_assessor = MentalRiskAssessor(model_path=visual_model, threshold=0.40, device="cpu")
                print(f"[RUN] Psychological visual fallback loaded: {visual_model.name}")
        else:
            print(f"[RUN] Psychological model not found, skipped: {mental_model}")

    report_server = None
    if report_port and report_port > 0:
        import report_server as rs

        rs.Handler.report_dir = report_dir
        rs.Handler.events_dir = event_dir
        rs.Handler.dri_path = BASE_DIR / "data" / "dri" / "history.csv"
        report_server = rs.ThreadingHTTPServer(("0.0.0.0", report_port), rs.Handler)
        threading.Thread(target=report_server.serve_forever, daemon=True).start()
        print(f"[RUN] Report/API server started: http://localhost:{report_port}")

    config = AlertConfig(
        threshold=threshold,
        fall_risk_enabled=not no_fall_risk,
        motion_gate_enabled=not disable_motion_gate,
        frame_step=max(1, frame_step),
        speech_interaction_enabled=not no_speech,
    )
    behavior_config = BehaviorConfig(
        aggregate_seconds=max(1.0, float(behavior_aggregate_seconds)),
        min_baseline_days=max(1, int(dri_baseline_min_days)),
    )
    fall_risk_config = FallRiskConfig(
        window_seconds=max(1.0, float(fall_risk_window_seconds)),
        min_window_frames=max(2, int(fall_risk_min_window_frames)),
        min_baseline_windows=max(1, int(fall_risk_min_baseline_windows)),
    )

    print(f"[RUN] Motion gate: {'OFF' if disable_motion_gate else 'ON'}")
    print(f"[RUN] Fall threshold: {threshold}")
    print(f"[RUN] Fall-risk window: {fall_risk_config.window_seconds}s, min_frames={fall_risk_config.min_window_frames}, baseline_windows={fall_risk_config.min_baseline_windows}")
    print(f"[RUN] Behavior aggregate: {behavior_config.aggregate_seconds}s, DRI baseline_min_days={behavior_config.min_baseline_days}")
    print(f"[RUN] Frame step: {config.frame_step}")
    print(f"[RUN] Speech interaction sampling: {'OFF' if no_speech else 'ON'}")

    service = FallAlertService(
        device=device,
        yolo_device=yolo_device,
        config=config,
        fall_risk_config=fall_risk_config,
        behavior_config=behavior_config,
        mental_assessor=mental_assessor,
        mental_visual_assessor=mental_visual_assessor,
        event_dir=event_dir,
        report_dir=report_dir,
        on_env_report=(lambda r: print(f"[ENV] quality_score={r['quality'].get('quality_score')}")) if args.env_report else None,
    )

    print(f"[RUN] Start source: {_redact_source(source)}")
    try:
        service.run(source=source, max_frames=max_frames, audio_source=audio_source)
    finally:
        if report_server is not None:
            report_server.shutdown()


if __name__ == "__main__":
    main()
