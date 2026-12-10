from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge LibreFace and YOLO Pose features by timestamp.")
    parser.add_argument("--face", required=True, help="LibreFace CSV path.")
    parser.add_argument("--pose", required=True, help="YOLO Pose CSV path.")
    parser.add_argument("--output", default="data/features/merged_features.csv")
    parser.add_argument("--status-output", default=None)
    parser.add_argument("--video-id", default=None)
    parser.add_argument("--label", default="未标注")
    parser.add_argument("--tolerance-sec", type=float, default=0.2)
    parser.add_argument(
        "--base",
        choices=["face", "pose"],
        default="face",
        help="Which stream defines output timestamps.",
    )
    return parser.parse_args()


def write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def prefix_columns(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    keep = {"frame_index", "timestamp_sec"}
    return df.rename(columns={col: col if col in keep else f"{prefix}_{col}" for col in df.columns})


def main() -> int:
    args = parse_args()
    face_path = Path(args.face)
    pose_path = Path(args.pose)
    output_path = Path(args.output)
    status_path = (
        Path(args.status_output)
        if args.status_output
        else output_path.with_suffix(output_path.suffix + ".status.json")
    )
    status: dict[str, Any] = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "face": str(face_path),
        "pose": str(pose_path),
        "requested_output": str(output_path),
        "ok": False,
    }

    try:
        face = pd.read_csv(face_path)
        pose = pd.read_csv(pose_path)
        for name, df in [("face", face), ("pose", pose)]:
            if "timestamp_sec" not in df.columns:
                raise ValueError(f"{name} CSV is missing timestamp_sec.")

        face = prefix_columns(face, "face").sort_values("timestamp_sec")
        pose = prefix_columns(pose, "pose").sort_values("timestamp_sec")

        if args.base == "face":
            left, right = face, pose
        else:
            left, right = pose, face

        merged = pd.merge_asof(
            left,
            right,
            on="timestamp_sec",
            direction="nearest",
            tolerance=args.tolerance_sec,
            suffixes=("", "_matched"),
        )
        metadata = pd.DataFrame(
            {
                "video_id": [args.video_id or face_path.stem] * len(merged),
                "label": [args.label] * len(merged),
            }
        )
        merged = pd.concat([metadata, merged.reset_index(drop=True)], axis=1)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(output_path, index=False)
        status.update(
            {
                "ok": True,
                "finished_at": datetime.now().isoformat(timespec="seconds"),
                "output": str(output_path),
                "rows": int(len(merged)),
                "columns": list(merged.columns),
                "face_rows": int(len(face)),
                "pose_rows": int(len(pose)),
                "base": args.base,
                "tolerance_sec": args.tolerance_sec,
            }
        )
        write_status(status_path, status)
        print(f"Merged features saved: {output_path}")
        print(f"Rows: {len(merged)}")
        print(f"Columns: {len(merged.columns)}")
        return 0
    except Exception as exc:
        status["error"] = str(exc)
        write_status(status_path, status)
        print(f"Feature merge failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
