from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR / "app"))

from fall_risk_predictor import FallRiskConfig, FallRiskPredictor  # noqa: E402


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_condition(
    pose_rows: list[dict[str, Any]],
    gate_by_frame: dict[int, bool],
    output_path: Path,
    baseline_path: Path,
    gate_enabled: bool,
    min_baseline_windows: int,
    window_seconds: float,
) -> list[dict[str, Any]]:
    predictor = FallRiskPredictor(
        replace(
            FallRiskConfig(),
            baseline_path=baseline_path,
            min_baseline_windows=min_baseline_windows,
            window_seconds=window_seconds,
        )
    )
    reports: list[dict[str, Any]] = []
    was_paused = False
    for row in pose_rows:
        frame_index = int(float(row["frame_index"]))
        timestamp_sec = float(row["timestamp_sec"])
        paused = gate_enabled and gate_by_frame.get(frame_index, False)
        if paused:
            if not was_paused:
                predictor.reset_window()
            was_paused = True
            continue
        if was_paused:
            predictor.reset_window()
            was_paused = False
        report = predictor.update(row, timestamp_sec)
        if report is not None:
            report["source"] = "offline_pose_gate_on" if gate_enabled else "offline_pose_gate_off"
            report["frame_index"] = frame_index
            reports.append(report)
    write_jsonl(output_path, reports)
    return reports


def main() -> int:
    ap = argparse.ArgumentParser(description="Run offline fall-risk ablation from exported pose rows and PTZ gate stats.")
    ap.add_argument("--pose-csv", required=True)
    ap.add_argument("--gate-csv", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--min-baseline-windows", type=int, default=5)
    ap.add_argument("--window-seconds", type=float, default=60.0)
    args = ap.parse_args()

    pose_rows = read_csv_rows(Path(args.pose_csv))
    gate_rows = read_csv_rows(Path(args.gate_csv))
    gate_by_frame = {
        int(float(row["frame_index"])): truthy(row.get("gate_paused"))
        for row in gate_rows
    }
    out_dir = Path(args.output_dir)
    off_reports = run_condition(
        pose_rows,
        gate_by_frame,
        out_dir / "offline_gate_off_fall_risk.jsonl",
        out_dir / "offline_gate_off_baseline.json",
        gate_enabled=False,
        min_baseline_windows=args.min_baseline_windows,
        window_seconds=args.window_seconds,
    )
    on_reports = run_condition(
        pose_rows,
        gate_by_frame,
        out_dir / "offline_gate_on_fall_risk.jsonl",
        out_dir / "offline_gate_on_baseline.json",
        gate_enabled=True,
        min_baseline_windows=args.min_baseline_windows,
        window_seconds=args.window_seconds,
    )
    print(f"Offline Gate OFF reports: {len(off_reports)}")
    print(f"Offline Gate ON reports: {len(on_reports)}")
    print(f"Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
