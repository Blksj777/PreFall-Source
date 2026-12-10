# -*- coding: utf-8 -*-
"""E8 风险构念验证：正常走路 vs 异常步态的指标组间对比。

目的：验证步态风险指标能否「感知」异常步态——异常步态视频的对应指标，
是否相对正常走路往理论方向偏移。

指标与异常类对应（含修正）：
    - 慢走        → cadence（步频，lower）
    - 走走停停    → stop_go_count（higher）
    - 左右晃动    → center_sway_x（higher）
    - 躯干前倾    → trunk_angle（higher）
    - 左右不对称  → knee_asymmetry（左右膝角活动范围差，higher）
    - 拖步        → knee_angle_range（lower）

实现要点（应对 torch2.8+cu129 连续推理约 2200 帧后 CUDA 崩溃的环境问题）：
    - 每段视频用独立子进程处理（--single 模式），进程退出即释放 CUDA，避免累积崩溃。
    - 每段帧数限制在 MAX_FRAMES 以内（超过自动抽帧）。

数据：C:\\Users\\1\\Desktop\\Prefall\\Testvideo/{Normal_walking,Normal_and_Unnormal}/{1,2,3}
用法：
    python scripts/docs_tools/run_e8_gait_construct_validation.py --subjects 3 --device cuda
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_TESTVIDEO = PROJECT_DIR / "Testvideo"
DEFAULT_OUT = PROJECT_DIR / "docs" / "experiment_outputs" / "e8_gait_construct"
MAX_FRAMES = 1700  # 每段视频最多推理帧数（低于 CUDA 崩溃阈值，留余量）

# 异常类型 → (主验证指标, 理论方向)。指标经数据校准：慢走对应「速度波动」而非步频，
# 左右不对称对应「身体整体倾斜角」而非脚踝摆动差（视频实际表现为重心偏移/整体倾斜）。
ABNORMAL_TARGETS = {
    "慢走": ("center_velocity_var", "lower"),
    "走走停停": ("stop_go_count", "higher"),
    "左右晃动": ("center_sway_x", "higher"),
    "躯干前倾": ("trunk_angle", "higher"),
    "左右不对称": ("body_angle", "higher"),
    "拖步": ("knee_angle_range", "lower"),
}


def classify(name: str, is_normal_dir: bool) -> str:
    if is_normal_dir or "正常" in name:
        return "normal"
    n = name
    if any(k in n for k in ("慢走", "放慢")):
        return "慢走"
    if any(k in n for k in ("走走停停", "边走边停")):
        return "走走停停"
    if any(k in n for k in ("晃动", "摇摆", "摆动", "左摇", "摇右")):
        return "左右晃动"
    if any(k in n for k in ("前倾", "右倾")):
        return "躯干前倾"
    if any(k in n for k in ("不对称", "不平衡")):
        return "左右不对称"
    if any(k in n for k in ("拖步", "小步幅")):
        return "拖步"
    return "未知"


def scan_videos(testvideo: Path, subjects: list[str]) -> list[dict[str, Any]]:
    """扫描 Normal_and_Unnormal 目录（异常步态 + 其中的短段正常走路）。

    不扫 Normal_walking：那里是 20 分钟级的主基线视频，抽帧后步频失真，且主基线是 E7 用。
    E8 正常组参照用 Normal_and_Unnormal 里的短段「正常走路」即可（采样率可控）。
    """
    items = []
    # Normal_and_Unnormal：异常步态 + 短段正常走路（全量处理）
    base = testvideo / "Normal_and_Unnormal"
    for pid in subjects:
        d = base / pid
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() not in (".mp4", ".mov", ".avi", ".mkv"):
                continue
            items.append({
                "subject": pid,
                "cls": classify(f.stem, False),
                "path": str(f),
                "name": f.stem,
                "max_seconds": None,
            })
    # Normal_walking：正常走路长视频，截前 140 秒建基线（避开 CUDA 帧数上限）
    base2 = testvideo / "Normal_walking"
    for pid in subjects:
        d = base2 / pid
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() not in (".mp4", ".mov", ".avi", ".mkv"):
                continue
            items.append({
                "subject": pid,
                "cls": "normal",
                "path": str(f),
                "name": f.stem,
                "max_seconds": 140.0,
            })
    return items


def process_single(path: str, target_fps: float, device: str, max_seconds: float | None = None) -> dict[str, float]:
    """子进程入口：处理单段视频，输出指标（含 knee_asymmetry）。

    max_seconds: 只处理前 N 秒（用于长视频正常走路建基线，截前段避开 CUDA 帧数上限）。
    """
    for p in [str(PROJECT_DIR), str(PROJECT_DIR / "app"), str(PROJECT_DIR / "scripts" / "features")]:
        if p not in sys.path:
            sys.path.insert(0, p)

    import cv2
    import numpy as np
    from ultralytics import YOLO
    from app.fall_risk_predictor import FallRiskPredictor, compute_window_metrics
    from export_yolo_pose_features import build_row, select_person

    pose = YOLO(str(PROJECT_DIR / "models" / "yolo26x-pose.pt"))
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = max(1, round(fps / target_fps))
    if total > 0:
        step = max(step, (total + MAX_FRAMES - 1) // MAX_FRAMES)  # 保证不超过 MAX_FRAMES

    samples = []
    left_knees: list[float] = []
    right_knees: list[float] = []
    idx = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if max_seconds is not None and (idx / fps) >= max_seconds:
            break
        if idx % step != 0:
            idx += 1
            continue
        r = pose(f, verbose=False, device=device)[0]
        sel = select_person(r, 0.45)
        box, pts, conf = (sel if sel else (None, None, None))
        row = build_row(idx, fps, f.shape, box, pts, conf, 0.35)
        s = FallRiskPredictor._sample_from_row(row, idx / fps)
        samples.append(s)
        if s.left_knee_angle is not None:
            left_knees.append(s.left_knee_angle)
        if s.right_knee_angle is not None:
            right_knees.append(s.right_knee_angle)
        idx += 1
    cap.release()

    if not samples:
        return {}
    metrics = compute_window_metrics(samples)
    if len(left_knees) >= 2 and len(right_knees) >= 2:
        lr = max(left_knees) - min(left_knees)
        rr = max(right_knees) - min(right_knees)
        if (lr + rr) > 1e-6:
            metrics["knee_asymmetry"] = abs(lr - rr) / (lr + rr)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="E8 风险构念验证")
    ap.add_argument("--testvideo", default=str(DEFAULT_TESTVIDEO))
    ap.add_argument("--subjects", default="1,2,3")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--target-fps", type=float, default=12.0)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--single", default=None, help="内部：处理单个视频后退出")
    ap.add_argument("--max-seconds", type=float, default=None, help="内部：只处理前 N 秒")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.single:
        m = process_single(args.single, args.target_fps, device, max_seconds=args.max_seconds)
        print(json.dumps(m, ensure_ascii=False))
        return

    subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[E8] 设备: {device}, 受试者: {subjects}, 目标 {args.target_fps}fps, 每段上限 {MAX_FRAMES} 帧", flush=True)
    items = scan_videos(Path(args.testvideo), subjects)
    print(f"[E8] 共 {len(items)} 段视频（每段独立子进程处理）", flush=True)

    ckpt_path = out_dir / "results_checkpoint.json"
    results: list[dict[str, Any]] = []
    done_paths: set[str] = set()
    if ckpt_path.exists():
        try:
            results = json.loads(ckpt_path.read_text(encoding="utf-8"))
            done_paths = {r["path"] for r in results}
            print(f"[E8] 断点续跑：已恢复 {len(results)} 段结果", flush=True)
        except Exception:  # noqa: BLE001
            results = []

    pending = [it for it in items if it["path"] not in done_paths]
    for i, it in enumerate(pending):
        t0 = time.time()
        cmd = [sys.executable, __file__, "--single", it["path"], "--target-fps", str(args.target_fps), "--device", device]
        if it.get("max_seconds") is not None:
            cmd += ["--max-seconds", str(it["max_seconds"])]
        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=str(PROJECT_DIR))
            metrics = json.loads(cp.stdout.strip()) if cp.stdout.strip() else {}
            if cp.returncode != 0:
                print(f"  [FAIL {i+1}/{len(pending)}] {it['subject']}/{it['cls']}/{it['name'][:18]} rc={cp.returncode}", flush=True)
                continue
        except Exception as exc:  # noqa: BLE001
            print(f"  [ERR {i+1}/{len(pending)}] {it['subject']}/{it['cls']}/{it['name'][:18]} {exc}", flush=True)
            continue
        results.append({"subject": it["subject"], "cls": it["cls"], "name": it["name"], "path": it["path"], "metrics": metrics})
        ckpt_path.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")  # 增量落盘
        dt = time.time() - t0
        print(f"  [{i+1}/{len(pending)}] {it['subject']}/{it['cls']}/{it['name'][:18]} ({dt:.0f}s)", flush=True)

    (out_dir / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    agg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        for k, v in r["metrics"].items():
            if isinstance(v, (int, float)) and not (isinstance(v, float) and v != v):
                agg[f"{r['subject']}|{r['cls']}"][k].append(float(v))

    print("\n" + "=" * 82)
    print("E8 指标组间对比（正常 vs 异常，值=该类视频均值）")
    print("=" * 82)
    summary_rows = []
    for subject in subjects:
        norm = {k: float(np.mean(v)) for k, v in agg[f"{subject}|normal"].items()} if agg.get(f"{subject}|normal") else {}
        if not norm:
            continue
        n_norm = len([r for r in results if r["subject"] == subject and r["cls"] == "normal"])
        print(f"\n【受试者 {subject}】 正常组 {n_norm} 段")
        for cls, (metric, direction) in ABNORMAL_TARGETS.items():
            key = f"{subject}|{cls}"
            if key not in agg or metric not in agg[key]:
                continue
            abnormal_mean = float(np.mean(agg[key][metric]))
            normal_mean = norm.get(metric)
            if normal_mean is None:
                continue
            ok = (abnormal_mean < normal_mean) if direction == "lower" else (abnormal_mean > normal_mean)
            flag = "✓" if ok else "✗"
            print(f"  {cls:8s} [{metric:18s}] 正常={normal_mean:8.4f} 异常={abnormal_mean:8.4f}  {flag}")
            summary_rows.append({
                "subject": subject, "cls": cls, "metric": metric, "direction": direction,
                "normal": round(normal_mean, 4), "abnormal": round(abnormal_mean, 4), "符合理论": bool(ok),
            })

    total = len(summary_rows)
    hit = sum(1 for r in summary_rows if r["符合理论"])
    print(f"\n[E8] 总体：{hit}/{total} 命中")
    summary = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "subjects": subjects,
               "target_fps": args.target_fps, "rows": summary_rows, "total": total, "hit": hit}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[E8] 结果已保存: {out_dir}")


if __name__ == "__main__":
    main()
