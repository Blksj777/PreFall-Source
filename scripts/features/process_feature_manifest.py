from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch export and merge face/pose features from a manifest CSV.")
    parser.add_argument("--manifest", default="data/labels/video_manifest.csv")
    parser.add_argument("--output-dir", default="data/features")
    parser.add_argument("--main-python", default=str(BASE_DIR / ".venv" / "Scripts" / "python.exe"))
    parser.add_argument("--libreface-env", default="libreface_env")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    required = {"video_id", "video_path", "label"}
    missing = required - set(rows[0].keys() if rows else [])
    if missing:
        raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
    return rows


def value(row: dict[str, str], key: str, default: str) -> str:
    raw = row.get(key, "").strip()
    return raw if raw else default


def run_command(command: list[str], dry_run: bool) -> None:
    print(" ".join(f'"{part}"' if " " in part else part for part in command))
    if dry_run:
        return
    subprocess.run(command, cwd=BASE_DIR, check=True)


def conda_python(env_name: str, script: str, args: list[str]) -> list[str]:
    return ["conda", "run", "-n", env_name, "python", script, *args]


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    status_path = output_dir / "batch_manifest_status.json"
    status: dict[str, Any] = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "manifest": str(manifest_path),
        "ok": False,
        "processed": [],
    }

    try:
        rows = read_manifest(manifest_path)
        face_dir = output_dir / "face"
        pose_dir = output_dir / "pose"
        merged_dir = output_dir / "merged"
        for directory in [face_dir, pose_dir, merged_dir]:
            directory.mkdir(parents=True, exist_ok=True)

        for row in rows:
            video_id = value(row, "video_id", "").strip()
            if not video_id:
                raise ValueError("video_id cannot be empty.")
            video_path = value(row, "video_path", "")
            label = value(row, "label", "未标注")
            rotate = value(row, "rotate", "none")
            crop = value(row, "crop", "")
            frame_step = value(row, "frame_step", "30")
            max_frames = value(row, "max_frames", "0")
            tolerance_sec = value(row, "tolerance_sec", "0.2")

            face_csv = face_dir / f"{video_id}_face.csv"
            pose_csv = pose_dir / f"{video_id}_pose.csv"
            merged_csv = merged_dir / f"{video_id}_merged.csv"
            if not args.overwrite and face_csv.exists() and pose_csv.exists() and merged_csv.exists():
                print(f"Skip existing outputs for {video_id}")
                status["processed"].append({"video_id": video_id, "skipped": True})
                continue

            face_args = [
                "scripts/features/export_libreface_features.py",
                "--input",
                video_path,
                "--output",
                str(face_csv),
                "--opencv-video",
                "--rotate",
                rotate,
                "--frame-step",
                frame_step,
            ]
            if max_frames != "0":
                face_args.extend(["--max-frames", max_frames])
            if crop:
                face_args.extend(["--crop", crop])
            run_command(conda_python(args.libreface_env, face_args[0], face_args[1:]), args.dry_run)

            pose_args = [
                "scripts/features/export_yolo_pose_features.py",
                "--input",
                video_path,
                "--output",
                str(pose_csv),
                "--rotate",
                rotate,
                "--frame-step",
                frame_step,
            ]
            if max_frames != "0":
                pose_args.extend(["--max-frames", max_frames])
            if crop:
                pose_args.extend(["--crop", crop])
            run_command([args.main_python, *pose_args], args.dry_run)

            merge_args = [
                "scripts/features/merge_feature_streams.py",
                "--face",
                str(face_csv),
                "--pose",
                str(pose_csv),
                "--output",
                str(merged_csv),
                "--video-id",
                video_id,
                "--label",
                label,
                "--tolerance-sec",
                tolerance_sec,
            ]
            run_command([args.main_python, *merge_args], args.dry_run)
            status["processed"].append(
                {
                    "video_id": video_id,
                    "label": label,
                    "face": str(face_csv),
                    "pose": str(pose_csv),
                    "merged": str(merged_csv),
                }
            )

        status["ok"] = True
        status["finished_at"] = datetime.now().isoformat(timespec="seconds")
        output_dir.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Batch status saved: {status_path}")
        return 0
    except Exception as exc:
        status["error"] = str(exc)
        output_dir.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Batch processing failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
