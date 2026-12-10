from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rewrite a video with OpenCV.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames-dir", default=None)
    parser.add_argument("--codec", default="mp4v")
    parser.add_argument(
        "--rotate",
        choices=["none", "clockwise", "counterclockwise", "180"],
        default="none",
    )
    parser.add_argument(
        "--crop",
        default=None,
        help="Optional crop after rotation, formatted as x,y,width,height.",
    )
    return parser.parse_args()


def rotate_frame(frame, mode: str):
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


def crop_frame(frame, crop: tuple[int, int, int, int] | None):
    if crop is None:
        return frame
    x, y, width, height = crop
    return frame[y : y + height, x : x + width]


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    frames_dir = Path(args.frames_dir) if args.frames_dir else None

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"Could not open input video: {input_path}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    output_size = (height, width) if args.rotate in {"clockwise", "counterclockwise"} else (width, height)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if frames_dir:
        frames_dir.mkdir(parents=True, exist_ok=True)

    crop = parse_crop(args.crop)
    if crop:
        output_size = (crop[2], crop[3])

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*args.codec),
        fps,
        output_size,
    )
    if not writer.isOpened():
        print(f"Could not open output video writer: {output_path}")
        return 1

    picks = {0, total // 4, total // 2, 3 * total // 4, max(total - 1, 0)}
    index = 0
    written = 0
    saved = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = rotate_frame(frame, args.rotate)
        frame = crop_frame(frame, crop)
        writer.write(frame)
        written += 1
        if frames_dir and index in picks:
            cv2.imwrite(str(frames_dir / f"frame_{index}.jpg"), frame)
            saved += 1
        index += 1

    cap.release()
    writer.release()

    print(f"input: {input_path}")
    print(f"output: {output_path}")
    print(f"size: {width}x{height}")
    print(f"output_size: {output_size[0]}x{output_size[1]}")
    print(f"rotate: {args.rotate}")
    print(f"crop: {args.crop or 'none'}")
    print(f"fps: {fps:.3f}")
    print(f"reported_frames: {total}")
    print(f"written_frames: {written}")
    print(f"saved_preview_frames: {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
