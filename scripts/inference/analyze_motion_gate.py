# -*- coding: utf-8 -*-
"""Analyze PTZ motion-gate statistics on a recorded video.

This script does not run YOLO. It reproduces the frame-stability gate logic and
reports how many frames would be skipped by the PTZ motion gate.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2


BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR / "app"))

from frame_stability import compute_motion_score, is_stable  # noqa: E402


def analyze_video(
    source: str,
    output_csv: Path | None,
    motion_threshold: float,
    stable_grace_frames: int,
    max_frames: int,
) -> dict[str, float | int]:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {source}")

    rows: list[dict[str, float | int | bool]] = []
    prev_gray = None
    unstable_frames = 0
    stable_frames = 0
    paused_frames = 0
    analyzed_frames = 0
    total_frames = 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0

    while True:
        if max_frames and total_frames >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is None:
            prev_gray = gray
            motion_score = 0.0
            stable = True
            paused = False
        else:
            motion_score = compute_motion_score(gray, prev_gray)
            prev_gray = gray
            stable = is_stable(motion_score, motion_threshold)
            if not stable:
                unstable_frames += 1
                stable_frames = 0
                paused = True
            else:
                stable_frames += 1
                paused = unstable_frames > 0 and stable_frames < stable_grace_frames
                if unstable_frames > 0 and stable_frames >= stable_grace_frames:
                    unstable_frames = 0

        if paused:
            paused_frames += 1
        else:
            analyzed_frames += 1
        rows.append({
            "frame_index": total_frames,
            "timestamp_sec": round(total_frames / fps, 3) if fps > 0 else "",
            "motion_score": round(float(motion_score), 6),
            "stable": stable,
            "gate_paused": paused,
        })
        total_frames += 1

    cap.release()

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["frame_index", "timestamp_sec", "motion_score", "stable", "gate_paused"])
            writer.writeheader()
            writer.writerows(rows)

    skipped_ratio = paused_frames / total_frames if total_frames else 0.0
    return {
        "total_frames": total_frames,
        "gate_paused_frames": paused_frames,
        "effective_analysis_frames": analyzed_frames,
        "gate_paused_ratio": round(skipped_ratio, 4),
        "fps": round(float(fps), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="统计云台静止闸门会跳过多少帧")
    ap.add_argument("--source", required=True, help="录制好的视频文件")
    ap.add_argument("--output", default=None, help="逐帧统计 CSV，可选")
    ap.add_argument("--motion-threshold", type=float, default=0.15)
    ap.add_argument("--stable-grace-frames", type=int, default=5)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    stats = analyze_video(
        source=args.source,
        output_csv=Path(args.output) if args.output else None,
        motion_threshold=args.motion_threshold,
        stable_grace_frames=args.stable_grace_frames,
        max_frames=args.max_frames,
    )
    print("云台闸门统计")
    print(f"- 总帧数: {stats['total_frames']}")
    print(f"- Gate 暂停帧数: {stats['gate_paused_frames']}")
    print(f"- 有效分析帧数: {stats['effective_analysis_frames']}")
    print(f"- 转动/暂停占比: {stats['gate_paused_ratio']}")
    print(f"- 视频 FPS: {stats['fps']}")


if __name__ == "__main__":
    main()
