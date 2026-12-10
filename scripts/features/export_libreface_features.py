from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export per-frame LibreFace facial behavior features."
    )
    parser.add_argument("--input", required=True, help="Input image or video path.")
    parser.add_argument(
        "--output",
        default="data/features/libreface_features.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--status-output",
        default=None,
        help="Optional status JSON path. Defaults to <output>.status.json.",
    )
    parser.add_argument("--device", default="cpu", help="cpu, cuda:0, cuda:1, ...")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--temp-dir", default="data/features/libreface_temp")
    parser.add_argument("--weights-dir", default="weights_libreface")
    parser.add_argument(
        "--opencv-video",
        action="store_true",
        help="Read video frames with OpenCV and process them as images.",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=15,
        help="Process every Nth frame when --opencv-video is enabled.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum processed frames for --opencv-video. 0 means no limit.",
    )
    parser.add_argument(
        "--rotate",
        choices=["none", "clockwise", "counterclockwise", "180"],
        default="none",
        help="Rotate frames before LibreFace processing in --opencv-video mode.",
    )
    parser.add_argument(
        "--crop",
        default=None,
        help="Optional crop after rotation in --opencv-video mode: x,y,width,height.",
    )
    parser.add_argument(
        "--model-choice",
        default="joint_au_detection_intensity_estimator",
        choices=["joint_au_detection_intensity_estimator", "separate_prediction_heads"],
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Keep an existing output file and let LibreFace create a unique name.",
    )
    return parser.parse_args()


def write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def as_libreface_path(path: Path | str) -> str:
    return str(path).replace("\\", "/")


def is_video_path(path: Path) -> bool:
    return path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".m4v"}


def rotate_frame(frame: Any, mode: str) -> Any:
    import cv2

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


def crop_frame(frame: Any, crop: tuple[int, int, int, int] | None) -> Any:
    if crop is None:
        return frame
    x, y, width, height = crop
    return frame[y : y + height, x : x + width]


def flatten_facial_attributes(pd: Any, attr: dict[str, Any]) -> dict[str, Any]:
    row = dict(attr)
    detected_aus = row.pop("detected_aus", {})
    au_intensities = row.pop("au_intensities", {})
    if detected_aus:
        row.update(pd.json_normalize(detected_aus).iloc[0].to_dict())
    if au_intensities:
        row.update(pd.json_normalize(au_intensities).iloc[0].to_dict())
    return row


def export_video_with_opencv(args: argparse.Namespace, input_path: Path, output_path: Path) -> dict[str, Any]:
    import cv2
    import pandas as pd
    import libreface

    crop = parse_crop(args.crop)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_dir = Path(args.temp_dir) / "opencv_frames" / input_path.stem
    frame_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    seen = 0
    processed = 0
    failed = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if seen % args.frame_step != 0:
            seen += 1
            continue

        frame = rotate_frame(frame, args.rotate)
        frame = crop_frame(frame, crop)
        frame_path = frame_dir / f"frame_{seen:06d}.jpg"
        cv2.imwrite(str(frame_path), frame)

        try:
            attr = libreface.get_facial_attributes_image(
                as_libreface_path(frame_path),
                model_choice=args.model_choice,
                temp_dir=as_libreface_path(Path(args.temp_dir) / "aligned"),
                device=args.device,
                weights_download_dir=as_libreface_path(args.weights_dir),
            )
            row = flatten_facial_attributes(pd, attr)
            row = {
                "frame_index": seen,
                "timestamp_sec": seen / fps,
                **row,
            }
            rows.append(row)
            processed += 1
        except Exception as exc:
            print(f"Frame {seen} skipped: {exc}")
            failed += 1

        seen += 1
        if args.max_frames and processed >= args.max_frames:
            break

    cap.release()

    if not rows:
        raise RuntimeError("No face was detected in sampled OpenCV frames.")

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return {
        "output": str(output_path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "opencv_video": True,
        "frame_step": args.frame_step,
        "max_frames": args.max_frames,
        "rotate": args.rotate,
        "crop": args.crop,
        "reported_frames": total_frames,
        "processed_frames": processed,
        "failed_sampled_frames": failed,
    }


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    status_path = (
        Path(args.status_output)
        if args.status_output
        else output_path.with_suffix(output_path.suffix + ".status.json")
    )

    started_at = datetime.now().isoformat(timespec="seconds")
    status: dict[str, Any] = {
        "started_at": started_at,
        "input": str(input_path),
        "requested_output": str(output_path),
        "device": args.device,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "ok": False,
    }

    if not input_path.exists():
        status["error"] = "Input file does not exist."
        write_status(status_path, status)
        print(f"Input file does not exist: {input_path}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Path(args.temp_dir).mkdir(parents=True, exist_ok=True)
    Path(args.weights_dir).mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not args.no_overwrite:
        output_path.unlink()

    try:
        import pandas as pd
        import libreface
    except Exception as exc:
        status["error"] = f"Failed to import LibreFace: {exc}"
        write_status(status_path, status)
        print(status["error"], file=sys.stderr)
        return 1

    if args.opencv_video and is_video_path(input_path):
        try:
            result = export_video_with_opencv(args, input_path, output_path)
        except Exception as exc:
            status["error"] = str(exc)
            write_status(status_path, status)
            print(f"OpenCV LibreFace export failed: {exc}", file=sys.stderr)
            return 1

        status.update(
            {
                "ok": True,
                "finished_at": datetime.now().isoformat(timespec="seconds"),
                **result,
            }
        )
        write_status(status_path, status)
        print(f"LibreFace features saved: {result['output']}")
        print(f"Rows: {result['rows']}")
        print(f"Columns: {len(result['columns'])}")
        return 0

    try:
        saved_path = libreface.get_facial_attributes(
            as_libreface_path(input_path),
            output_save_path=as_libreface_path(output_path),
            model_choice=args.model_choice,
            temp_dir=as_libreface_path(args.temp_dir),
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            weights_download_dir=as_libreface_path(args.weights_dir),
        )
    except Exception as exc:
        status["error"] = str(exc)
        write_status(status_path, status)
        print(f"LibreFace export failed: {exc}", file=sys.stderr)
        return 1

    if not saved_path:
        status["error"] = "No face was detected, so LibreFace did not save a CSV."
        write_status(status_path, status)
        print(status["error"], file=sys.stderr)
        return 2

    actual_output = Path(saved_path)
    if not actual_output.exists():
        status["error"] = f"LibreFace reported an output that does not exist: {saved_path}"
        write_status(status_path, status)
        print(status["error"], file=sys.stderr)
        return 1

    df = pd.read_csv(actual_output)
    status.update(
        {
            "ok": True,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "output": str(actual_output),
            "rows": int(len(df)),
            "columns": list(df.columns),
        }
    )
    write_status(status_path, status)

    print(f"LibreFace features saved: {actual_output}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
