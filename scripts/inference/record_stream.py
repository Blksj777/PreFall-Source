# -*- coding: utf-8 -*-
"""Record a camera/video stream to an MP4 file for experiment evidence.

This is a lightweight utility for temporary field tests. It does not run any
YOLO/LSTM inference and can read the same source configured for run_service.py.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2


BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = BASE_DIR / "data" / "recordings"


def _env_first(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def _redact_source(source: str | int | None) -> str:
    if source is None:
        return "<未配置>"
    text = str(source)
    if "://" not in text or "@" not in text:
        return text
    scheme, rest = text.split("://", 1)
    return f"{scheme}://***@{rest.split('@', 1)[1]}"


def _open_capture(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    return cv2.VideoCapture(source)


def _make_output_path(output: str | None, output_dir: Path, prefix: str) -> Path:
    if output:
        return Path(output)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{prefix}_{stamp}.mp4"


def record_stream(
    source: str,
    output: Path,
    duration: float,
    fps: float,
    reconnect: bool,
    reconnect_delay: float,
    max_empty_reads: int,
) -> int:
    cap = _open_capture(source)
    if not cap.isOpened():
        print(f"[REC] 无法打开视频源: {_redact_source(source)}", file=sys.stderr)
        return 2

    writer: cv2.VideoWriter | None = None
    frame_count = 0
    empty_reads = 0
    started = time.monotonic()
    last_report = started

    print(f"[REC] 开始录制: {_redact_source(source)}")
    print(f"[REC] 输出文件: {output}")
    print(f"[REC] 录制时长: {duration:.1f}s, 输出 FPS: {fps:.2f}")

    try:
        while True:
            if duration > 0 and time.monotonic() - started >= duration:
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                empty_reads += 1
                if reconnect and empty_reads >= max_empty_reads:
                    print(f"[REC] 读流失败，{reconnect_delay:.1f}s 后重连...")
                    cap.release()
                    time.sleep(reconnect_delay)
                    cap = _open_capture(source)
                    empty_reads = 0
                    if not cap.isOpened():
                        print("[REC] 重连失败，继续等待...")
                    continue
                time.sleep(0.05)
                continue

            empty_reads = 0
            if writer is None:
                h, w = frame.shape[:2]
                output.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(output),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    max(fps, 1.0),
                    (w, h),
                )
                if not writer.isOpened():
                    print(f"[REC] 无法创建输出文件: {output}", file=sys.stderr)
                    return 3
                print(f"[REC] 首帧尺寸: {w}x{h}")

            writer.write(frame)
            frame_count += 1

            now = time.monotonic()
            if now - last_report >= 10.0:
                elapsed = now - started
                actual_fps = frame_count / elapsed if elapsed > 0 else 0.0
                print(f"[REC] 已录 {elapsed:.1f}s, {frame_count} 帧, 实际读帧 {actual_fps:.2f} fps")
                last_report = now
    except KeyboardInterrupt:
        print("[REC] 收到中断，正在保存已录内容...")
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    elapsed = time.monotonic() - started
    if frame_count == 0:
        print("[REC] 未读到有效帧，未生成可用视频", file=sys.stderr)
        return 4

    print(f"[REC] 完成: {frame_count} 帧, {elapsed:.1f}s, 文件={output}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="录制摄像头/视频流到 MP4")
    ap.add_argument("--source", default=None, help="视频源；未传则读 PREFALL_VIDEO_SOURCE/STREAM_URL/RTSP_URL")
    ap.add_argument("--output", default=None, help="输出 mp4 路径；未传则写入 data/recordings/")
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="默认输出目录")
    ap.add_argument("--prefix", default="recording", help="自动文件名前缀")
    ap.add_argument("--duration", type=float, default=60.0, help="录制秒数；0 表示直到 Ctrl+C")
    ap.add_argument("--fps", type=float, default=15.0, help="写入 mp4 的 FPS")
    ap.add_argument("--no-reconnect", action="store_true", help="读流失败时不自动重连")
    ap.add_argument("--reconnect-delay", type=float, default=3.0, help="重连等待秒数")
    ap.add_argument("--max-empty-reads", type=int, default=50, help="连续读空多少次后重连")
    args = ap.parse_args()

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
        raise SystemExit("缺少视频源。请传 --source，或设置 PREFALL_VIDEO_SOURCE。")

    output = _make_output_path(args.output, Path(args.output_dir), args.prefix)
    raise SystemExit(record_stream(
        source=source,
        output=output,
        duration=args.duration,
        fps=args.fps,
        reconnect=not args.no_reconnect,
        reconnect_delay=args.reconnect_delay,
        max_empty_reads=args.max_empty_reads,
    ))


if __name__ == "__main__":
    main()
