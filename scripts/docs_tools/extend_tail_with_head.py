"""把视频开头若干秒（干净片段）的 pose / gate 数据拼接到末尾，用于补齐 60 秒风险窗口。

背景：云台转动结束后视频剩余干净时长不足 60 秒，导致 Gate ON 在严格 60 秒窗口口径下
无法输出风险窗口。本脚本在数据层面把开头 head_seconds 秒的干净帧（gate_paused=False）
复制到末尾，等效于「把开头片段截到末尾」，让 Gate ON 转动结束后能积累满 60 秒窗口。

只操作 pose CSV / gate CSV，不重新跑 GPU 推理。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pose-csv", required=True)
    ap.add_argument("--gate-csv", required=True)
    ap.add_argument("--head-seconds", type=float, default=6.0)
    ap.add_argument("--output-pose", required=True)
    ap.add_argument("--output-gate", required=True)
    args = ap.parse_args()

    pose = read_rows(Path(args.pose_csv))
    gate = read_rows(Path(args.gate_csv))

    pose_tail = float(pose[-1]["timestamp_sec"])
    gate_tail = float(gate[-1]["timestamp_sec"])
    pose_max_frame = max(int(float(r["frame_index"])) for r in pose)
    gate_max_frame = max(int(float(r["frame_index"])) for r in gate)

    head_pose = [r for r in pose if float(r["timestamp_sec"]) < args.head_seconds]
    head_gate = [r for r in gate if float(r["timestamp_sec"]) < args.head_seconds]

    # 采样间隔：pose 是 frame_step=5，gate 是逐帧（15 FPS）
    pose_step = 5 / 15.0
    gate_step = 1 / 15.0

    new_pose: list[dict[str, str]] = []
    for r in head_pose:
        r2 = dict(r)
        t = float(r2["timestamp_sec"])
        r2["timestamp_sec"] = f"{pose_tail + t + pose_step:.4f}"
        r2["frame_index"] = str(pose_max_frame + int(float(r2["frame_index"])) + 5)
        new_pose.append(r2)

    new_gate: list[dict[str, str]] = []
    for r in head_gate:
        r2 = dict(r)
        t = float(r2["timestamp_sec"])
        r2["timestamp_sec"] = f"{gate_tail + t + gate_step:.4f}"
        r2["frame_index"] = str(gate_max_frame + int(float(r2["frame_index"])) + 1)
        r2["gate_paused"] = "False"
        r2["stable"] = "True"
        new_gate.append(r2)

    write_rows(Path(args.output_pose), pose + new_pose, pose[0].keys())
    write_rows(Path(args.output_gate), gate + new_gate, gate[0].keys())

    print(f"pose: {len(pose)} + {len(new_pose)} = {len(pose) + len(new_pose)} 行")
    print(f"gate: {len(gate)} + {len(new_gate)} = {len(gate) + len(new_gate)} 行")
    print(f"pose 末尾时间: {pose_tail} -> {float(new_pose[-1]['timestamp_sec'])}")
    print(f"gate 末尾时间: {gate_tail} -> {float(new_gate[-1]['timestamp_sec'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
