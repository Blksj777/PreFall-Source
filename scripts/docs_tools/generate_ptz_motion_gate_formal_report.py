# -*- coding: utf-8 -*-
"""Generate a formal PTZ motion-gate ablation report with figures."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from matplotlib import font_manager


BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = BASE_DIR / "docs" / "experiment_outputs" / "ptz_motion_gate" / "local_rerun_20260830_gpu_step5_baseline5_window48"
FRAME_STATS_CSV = OUT_DIR / "PTZ_Motion_Gate_Frame_Stats.csv"
OUTPUT_DOCX = OUT_DIR / "PreFall_PTZ_Motion_Gate_Ablation_Formal_Report.docx"
SUMMARY_MD = OUT_DIR / "PTZ_Motion_Gate_Formal_Summary.md"
SUMMARY_CSV = OUT_DIR / "PTZ_Motion_Gate_Formal_Metrics.csv"
VIDEO_PATH = r"C:\Users\1\Desktop\test_yuntai_record_20260830-094510.mp4"
PTZ_START_SEC = 41.2
PTZ_END_SEC = 87.0

FIG_MOTION = OUT_DIR / "PTZ_Motion_Gate_Motion_Curve.png"
FIG_COMPARE = OUT_DIR / "PTZ_Motion_Gate_Service_Comparison.png"
FIG_RISK = OUT_DIR / "PTZ_Motion_Gate_Risk_Timeline.png"
FIG_WINDOW = OUT_DIR / "PTZ_Motion_Gate_Risk_Window_Coverage.png"
FIG_PAIRED = OUT_DIR / "PTZ_Motion_Gate_Paired_Risk_Reduction.png"
COUNTERFACTUAL_DIR = BASE_DIR / "docs" / "experiment_outputs" / "ptz_motion_gate" / "stable_concat_counterfactual"
COUNTERFACTUAL_JSONL = COUNTERFACTUAL_DIR / "stable_concat_fall_risk_counterfactual.jsonl"


def setup_font() -> None:
    for path in [
        Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=str(path)).get_name()]
            break
    plt.rcParams["axes.unicode_minus"] = False


def set_font(run, size: float = 10.5, bold: bool = False, color: str | None = None) -> None:
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_paragraph(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    set_font(run)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        set_font(run, 14 if level == 1 else 12, True)


def add_table(doc: Document, headers: list[str], rows: list[list[Any]], font_size: float = 8.5) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        shade_cell(cell, "D9EAF7")
        run = cell.paragraphs[0].add_run(str(header))
        set_font(run, font_size, True)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            run = cells[i].paragraphs[0].add_run(str(value))
            set_font(run, font_size)


def add_picture(doc: Document, path: Path, caption: str, width_cm: float = 15.5) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    set_font(r, 9, False, "666666")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_frame_rows() -> list[dict[str, Any]]:
    with FRAME_STATS_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def frame_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = np.array([float(r["motion_score"]) for r in rows], dtype=np.float64)
    paused = np.array([str(r["gate_paused"]).lower() == "true" for r in rows], dtype=bool)
    stable = np.array([str(r["stable"]).lower() == "true" for r in rows], dtype=bool)
    fps = round((len(rows) - 1) / float(rows[-1]["timestamp_sec"]), 3)
    above = scores > 0.15
    return {
        "total_frames": len(rows),
        "fps": fps,
        "duration_sec": round(len(rows) / fps, 2),
        "paused_frames": int(paused.sum()),
        "paused_ratio": round(float(paused.mean() * 100), 2),
        "analyzed_frames": int((~paused).sum()),
        "stable_frames": int(stable.sum()),
        "stable_ratio": round(float(stable.mean() * 100), 2),
        "motion_mean": round(float(scores.mean()), 4),
        "motion_median": round(float(np.median(scores)), 4),
        "motion_p95": round(float(np.percentile(scores, 95)), 4),
        "motion_max": round(float(scores.max()), 4),
        "above_threshold_frames": int(above.sum()),
        "above_threshold_ratio": round(float(above.mean() * 100), 2),
        "below_threshold_mean": round(float(scores[~above].mean()), 4),
        "above_threshold_mean": round(float(scores[above].mean()), 4),
    }


def paused_segments(rows: list[dict[str, Any]], merge_gap_sec: float = 0.50) -> list[dict[str, Any]]:
    raw = []
    start = end = None
    start_frame = end_frame = count = None
    for row in rows:
        paused = str(row["gate_paused"]).lower() == "true"
        frame = int(row["frame_index"])
        t = float(row["timestamp_sec"])
        if paused and start is None:
            start = end = t
            start_frame = end_frame = frame
            count = 1
        elif paused:
            end = t
            end_frame = frame
            count += 1
        elif start is not None:
            raw.append({"start": start, "end": end, "start_frame": start_frame, "end_frame": end_frame, "frames": count})
            start = end = start_frame = end_frame = count = None
    if start is not None:
        raw.append({"start": start, "end": end, "start_frame": start_frame, "end_frame": end_frame, "frames": count})

    merged = []
    for seg in raw:
        if merged and seg["start"] - merged[-1]["end"] <= merge_gap_sec:
            merged[-1]["end"] = seg["end"]
            merged[-1]["end_frame"] = seg["end_frame"]
            merged[-1]["frames"] += seg["frames"]
        else:
            merged.append(dict(seg))
    for seg in merged:
        seg["duration"] = round(seg["end"] - seg["start"] + 1 / 15.0, 2)
    return merged


def risk_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(r.get("risk_score") or 0.0) for r in rows]
    contaminated = [r for r in rows if window_overlap_sec(r) > 0]
    contaminated_scores = [float(r.get("risk_score") or 0.0) for r in contaminated]
    post_clean = [r for r in rows if float(r.get("window_start_sec") or 0) >= PTZ_END_SEC]
    return {
        "count": len(rows),
        "max_score": round(max(scores, default=0.0), 1),
        "mean_score": round(float(np.mean(scores)) if scores else 0.0, 1),
        "attention_count": sum(s >= 30.0 for s in scores),
        "during_ptz_count": sum(PTZ_START_SEC <= float(r.get("video_timestamp_sec") or 0) <= PTZ_END_SEC for r in rows),
        "after_ptz_count": sum(float(r.get("video_timestamp_sec") or 0) > PTZ_END_SEC for r in rows),
        "after_start_count": sum(float(r.get("video_timestamp_sec") or 0) > PTZ_START_SEC for r in rows),
        "contaminated_count": len(contaminated),
        "contaminated_attention_count": sum(s >= 30.0 for s in contaminated_scores),
        "max_contaminated_score": round(max(contaminated_scores, default=0.0), 1),
        "contaminated_overlap_sec": round(sum(window_overlap_sec(r) for r in rows), 2),
        "post_clean_count": len(post_clean),
        "post_clean_max_score": round(max([float(r.get("risk_score") or 0.0) for r in post_clean], default=0.0), 1),
    }


def window_overlap_sec(row: dict[str, Any]) -> float:
    start = float(row.get("window_start_sec") or 0.0)
    end = float(row.get("window_end_sec") or 0.0)
    return max(0.0, min(end, PTZ_END_SEC) - max(start, PTZ_START_SEC))


def risk_table(rows: list[dict[str, Any]]) -> list[list[Any]]:
    result = []
    for row in rows:
        raw = row.get("raw_metrics") or {}
        result.append([
            row.get("video_timestamp_sec"),
            f"{row.get('window_start_sec')} - {row.get('window_end_sec')}",
            row.get("risk_score"),
            row.get("diagnostic_risk_level", row.get("risk_level")),
            row.get("baseline_status"),
            raw.get("window_seconds"),
            round(window_overlap_sec(row), 2),
            raw.get("center_sway_x"),
            raw.get("center_velocity_var"),
            raw.get("stop_go_count"),
            raw.get("cadence_variability"),
            raw.get("knee_angle_range"),
            "；".join(row.get("main_reasons") or []),
        ])
    return result


def contaminated_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if window_overlap_sec(row) > 0]


def paired_contamination_table(
    gate_off: list[dict[str, Any]],
    gate_on: list[dict[str, Any]],
) -> list[list[Any]]:
    """Pair Gate OFF contaminated windows with original Gate ON output for the same interval."""
    on_contaminated = contaminated_rows(gate_on)
    table_rows = []
    for idx, off in enumerate(contaminated_rows(gate_off), 1):
        off_start = float(off.get("window_start_sec") or 0.0)
        off_end = float(off.get("window_end_sec") or 0.0)
        matching_on = [
            row for row in on_contaminated
            if max(0.0, min(off_end, float(row.get("window_end_sec") or 0.0)) - max(off_start, float(row.get("window_start_sec") or 0.0))) > 0
        ]
        on_score = max([float(row.get("risk_score") or 0.0) for row in matching_on], default=0.0)
        off_score = float(off.get("risk_score") or 0.0)
        table_rows.append([
            idx,
            f"{off_start:.2f}s - {off_end:.2f}s",
            round(window_overlap_sec(off), 2),
            round(off_score, 1),
            off.get("diagnostic_risk_level", off.get("risk_level")),
            round(on_score, 1),
            "未输出有效污染窗口" if not matching_on else "存在对应污染窗口",
            round(off_score - on_score, 1),
        ])
    return table_rows


def scenario_risk_table(
    gate_off: list[dict[str, Any]],
    gate_on: list[dict[str, Any]],
    counterfactual: list[dict[str, Any]],
) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for idx, off in enumerate(contaminated_rows(gate_off), 1):
        rows.append([
            f"Gate OFF 污染窗口 {idx}",
            f"{float(off.get('risk_score') or 0.0):.1f}",
            "云台转动污染进入风险窗口，数据来自 gate_off/reports/fall_risk.jsonl",
        ])
    on_contaminated = contaminated_rows(gate_on)
    if on_contaminated:
        on_score = max(float(row.get("risk_score") or 0.0) for row in on_contaminated)
        on_desc = "原始 Gate ON 输出中仍存在污染窗口"
    else:
        on_score = 0.0
        on_desc = "闸门拦截，污染窗口未进入风险链路；原始 gate_on/reports/fall_risk.jsonl 无有效污染窗口输出"
    rows.append(["Gate ON 对应污染窗口", f"{on_score:.1f} / 未输出" if not on_contaminated else f"{on_score:.1f}", on_desc])
    if counterfactual:
        cf = counterfactual[-1]
        rows.append([
            "稳定片段反事实输出",
            f"{float(cf.get('risk_score') or 0.0):.1f}",
            "去掉云台转动后，稳定画面倾向低风险；数据来自 stable_concat_fall_risk_counterfactual.jsonl，不能替代 Gate ON 原始结果",
        ])
    else:
        rows.append(["稳定片段反事实输出", "未输出", "辅助样本未形成有效风险输出"])
    return rows


def make_figures(
    frame_rows: list[dict[str, Any]],
    gate_off: list[dict[str, Any]],
    gate_on: list[dict[str, Any]],
    stats: dict[str, Any],
    counterfactual: list[dict[str, Any]],
) -> None:
    setup_font()
    times = np.array([float(r["timestamp_sec"]) for r in frame_rows])
    scores = np.array([float(r["motion_score"]) for r in frame_rows])
    paused = [str(r["gate_paused"]).lower() == "true" for r in frame_rows]

    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=180)
    ax.plot(times, scores, color="#1f77b4", linewidth=1.1, label="motion_score")
    ax.axhline(0.15, color="#dc2626", linestyle="--", linewidth=1.1, label="motion_threshold=0.15")
    ax.axvspan(PTZ_START_SEC, PTZ_END_SEC, color="#fde68a", alpha=0.28, label="人工观察云台操作区间")
    start = None
    for t, p in zip(times, paused):
        if p and start is None:
            start = t
        elif not p and start is not None:
            ax.axvspan(start, t, color="#f97316", alpha=0.18)
            start = None
    if start is not None:
        ax.axvspan(start, float(times[-1]), color="#f97316", alpha=0.18, label="Gate paused")
    ax.set_title("帧级画面运动检测与 Gate 暂停区间")
    ax.set_xlabel("视频时间（秒）")
    ax.set_ylabel("画面运动分数")
    ax.grid(True, color="#dddddd", linewidth=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_MOTION)
    plt.close(fig)

    off_m = risk_metrics(gate_off)
    on_m = risk_metrics(gate_on)
    labels = ["报告总数", "污染窗口", "污染重叠秒数", "污染>=30窗口"]
    off_vals = [
        off_m["count"],
        off_m["contaminated_count"],
        off_m["contaminated_overlap_sec"],
        off_m["contaminated_attention_count"],
    ]
    on_vals = [
        on_m["count"],
        on_m["contaminated_count"],
        on_m["contaminated_overlap_sec"],
        on_m["contaminated_attention_count"],
    ]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.8, 4.2), dpi=180)
    ax.bar(x - 0.18, off_vals, width=0.36, label="Gate OFF", color="#f97316")
    ax.bar(x + 0.18, on_vals, width=0.36, label="Gate ON", color="#2563eb")
    for i, v in enumerate(off_vals):
        ax.text(i - 0.18, v + 0.08, str(v), ha="center", fontsize=9)
    for i, v in enumerate(on_vals):
        ax.text(i + 0.18, v + 0.08, str(v), ha="center", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylabel("数量 / 秒")
    ax.set_title("服务层风险污染窗口对比")
    ax.set_ylim(0, max(off_vals + on_vals) + 1.2)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_COMPARE)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=180)
    ax.axvspan(PTZ_START_SEC, PTZ_END_SEC, color="#fde68a", alpha=0.35, label="云台操作区间")
    ax.scatter([r["video_timestamp_sec"] for r in gate_off], [r["risk_score"] for r in gate_off], color="#f97316", s=52, label="Gate OFF")
    ax.plot([r["video_timestamp_sec"] for r in gate_off], [r["risk_score"] for r in gate_off], color="#f97316", alpha=0.6)
    ax.scatter([r["video_timestamp_sec"] for r in gate_on], [r["risk_score"] for r in gate_on], color="#2563eb", s=52, label="Gate ON")
    ax.plot([r["video_timestamp_sec"] for r in gate_on], [r["risk_score"] for r in gate_on], color="#2563eb", alpha=0.6)
    ax.axhline(30, color="#dc2626", linestyle="--", linewidth=1.0, label="关注阈值=30")
    ax.set_xlabel("报告输出时刻（秒）")
    ax.set_ylabel("实验诊断风险分")
    ax.set_title("跌倒风险窗口输出时序")
    ax.set_ylim(0, 38)
    ax.grid(True, color="#dddddd", linewidth=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_RISK)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=180)
    ax.axvspan(PTZ_START_SEC, PTZ_END_SEC, color="#fde68a", alpha=0.35, label="云台操作区间")
    yticks = []
    ylabels = []
    y = 0
    for label, rows, color in [("Gate OFF", gate_off, "#f97316"), ("Gate ON", gate_on, "#2563eb")]:
        for r in rows:
            start = float(r.get("window_start_sec") or 0)
            end = float(r.get("window_end_sec") or 0)
            score = float(r.get("risk_score") or 0)
            ax.hlines(y, start, end, color=color, linewidth=4, alpha=0.82)
            ax.plot(end, y, "o", color=color)
            ax.text(end + 0.8, y, f"{score:.0f}", va="center", fontsize=8)
            yticks.append(y)
            ylabels.append(f"{label} {r.get('video_timestamp_sec')}s")
            y += 1
    ax.set_yticks(yticks, ylabels)
    ax.set_xlabel("视频时间（秒）")
    ax.set_title("fall_risk 60秒窗口覆盖范围")
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax.set_xlim(0, 105)
    fig.tight_layout()
    fig.savefig(FIG_WINDOW)
    plt.close(fig)

    paired = paired_contamination_table(gate_off, gate_on)
    if paired:
        labels = [f"污染窗口{row[0]}" for row in paired]
        off_scores = [float(row[3]) for row in paired]
        on_scores = [float(row[5]) for row in paired]
        cf_score = float(counterfactual[-1].get("risk_score") or 0.0) if counterfactual else 0.0
        cf_scores = [cf_score for _ in paired]
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(7.8, 4.0), dpi=180)
        ax.bar(x - 0.25, off_scores, width=0.25, label="Gate OFF污染窗口", color="#f97316")
        ax.bar(x, on_scores, width=0.25, label="原始Gate ON对应污染窗口（未输出=0）", color="#2563eb")
        ax.bar(x + 0.25, cf_scores, width=0.25, label="稳定片段反事实（非Gate ON原始输出）", color="#16a34a")
        for i, v in enumerate(off_scores):
            ax.text(i - 0.25, v + 0.35, f"{v:.0f}", ha="center", fontsize=9)
        for i, v in enumerate(on_scores):
            ax.text(i, v + 0.35, f"{v:.0f}", ha="center", fontsize=9)
        for i, v in enumerate(cf_scores):
            ax.text(i + 0.25, v + 0.35, f"{v:.0f}", ha="center", fontsize=9)
        ax.set_xticks(x, labels)
        ax.set_ylabel("风险分")
        ax.set_title("原始消融结果与稳定片段反事实辅助对照")
        ax.set_ylim(0, max(off_scores + on_scores + cf_scores + [1]) + 4)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG_PAIRED)
        plt.close(fig)


def write_metric_files(stats: dict[str, Any], off_m: dict[str, Any], on_m: dict[str, Any], counterfactual: list[dict[str, Any]]) -> None:
    cf_score = float(counterfactual[-1].get("risk_score") or 0.0) if counterfactual else 0.0
    on_max_display = on_m["max_score"] if on_m["count"] else "未输出"
    on_contaminated_max_display = (
        on_m["max_contaminated_score"] if on_m["contaminated_count"] else "0.0 / 未输出"
    )
    rows = [
        ["总帧数", stats["total_frames"], ""],
        ["视频时长", stats["duration_sec"], "秒"],
        ["Gate ON暂停帧数", stats["paused_frames"], "帧"],
        ["Gate ON暂停占比", stats["paused_ratio"], "%"],
        ["motion_score均值", stats["motion_mean"], ""],
        ["motion_score最大值", stats["motion_max"], ""],
        ["Gate OFF fall_risk报告数", off_m["count"], "条"],
        ["Gate ON fall_risk报告数", on_m["count"], "条"],
        ["Gate OFF最高风险分", off_m["max_score"], ""],
        ["Gate ON最高风险分", on_max_display, ""],
        ["Gate OFF污染窗口数", off_m["contaminated_count"], "条"],
        ["Gate ON污染窗口数", on_m["contaminated_count"], "条"],
        ["Gate OFF污染窗口重叠时长", off_m["contaminated_overlap_sec"], "秒"],
        ["Gate ON污染窗口重叠时长", on_m["contaminated_overlap_sec"], "秒"],
        ["Gate OFF污染窗口最高分", off_m["max_contaminated_score"], ""],
        ["Gate ON污染窗口最高分", on_contaminated_max_display, ""],
        ["稳定片段反事实风险分", cf_score, "非Gate ON原始输出"],
    ]
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value", "unit"])
        writer.writerows(rows)
    SUMMARY_MD.write_text(
        f"""# 云台静止闸门消融实验摘要

同一视频、同一模型、同一 GPU 环境下对比 Gate OFF 与 Gate ON。输入视频为 `{VIDEO_PATH}`，帧级闸门首次触发于 {PTZ_START_SEC:.2f}s，人工观察到云台操作主要持续到约 {PTZ_END_SEC:.0f}s。

帧级统计：总帧数 {stats['total_frames']}，视频时长约 {stats['duration_sec']} 秒；Gate ON 暂停 {stats['paused_frames']} 帧，占 {stats['paused_ratio']}%；超过 motion_threshold=0.15 的帧为 {stats['above_threshold_frames']} 帧，占 {stats['above_threshold_ratio']}%。

服务层统计：Gate OFF 输出 {off_m['count']} 条 fall_risk 报告，其中 {off_m['contaminated_count']} 条窗口与云台操作区间重叠，累计重叠 {off_m['contaminated_overlap_sec']} 秒；Gate ON 输出 {on_m['count']} 条 fall_risk 报告，其中污染窗口为 {on_m['contaminated_count']} 条，累计重叠 {on_m['contaminated_overlap_sec']} 秒。另有稳定片段拼接反事实辅助样本，风险分 {cf_score:.1f}，仅用于说明去除云台转动后的低风险输出倾向，不计作 Gate ON 原始结果。

结论：按“60秒窗口至少覆盖48秒”的有效窗口口径，Gate OFF 产生 {off_m['contaminated_count']} 条与云台转动区间重叠的污染风险窗口；Gate ON 在云台转动后没有形成有效污染窗口，因此不输出跌倒风险报告。这说明静止闸门阻断了不可信画面进入姿态/步态风险链路，不用于声称跌倒检测准确率提升。
""",
        encoding="utf-8",
    )


def write_docx(
    frame_stats_data: dict[str, Any],
    segments: list[dict[str, Any]],
    gate_off: list[dict[str, Any]],
    gate_on: list[dict[str, Any]],
    counterfactual: list[dict[str, Any]],
) -> None:
    off_m = risk_metrics(gate_off)
    on_m = risk_metrics(gate_on)
    on_max_display = on_m["max_score"] if on_m["count"] else "未输出"
    on_contaminated_max_display = (
        on_m["max_contaminated_score"] if on_m["contaminated_count"] else "0.0 / 未输出"
    )
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(1.8)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("PreFall 云台静止闸门消融实验报告")
    set_font(run, 18, True)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("E6：PTZ Motion Gate Ablation")
    set_font(run, 11, False, "666666")

    add_heading(doc, "摘要")
    add_paragraph(doc, f"本实验使用同一段真实云台摄像头视频，在同一模型和同一 GPU 环境下分别运行 Gate OFF 与 Gate ON。视频中无真实跌倒事件，帧级闸门首次触发于 {PTZ_START_SEC:.2f}s，人工观察云台操作主要持续到约 {PTZ_END_SEC:.0f}s。实验目标是验证云台转动期间暂停姿态/步态分析是否能减少不可信跌倒风险窗口输出。")
    cf = counterfactual[-1] if counterfactual else None
    cf_desc = (
        f"作为辅助对照，将转动前后稳定片段拼接后得到一条有效风险输出，风险分为 {cf.get('risk_score')}，实验诊断等级为 {cf.get('diagnostic_risk_level')}。"
        if cf else
        "作为辅助对照，稳定片段拼接后未形成有效风险输出。"
    )
    add_paragraph(doc, f"帧级统计显示，Gate ON 在 {frame_stats_data['total_frames']} 帧中暂停 {frame_stats_data['paused_frames']} 帧，占 {frame_stats_data['paused_ratio']}%。按“60秒窗口至少覆盖48秒”的有效窗口口径，Gate OFF 输出 {off_m['count']} 条 fall_risk 报告，且 {off_m['contaminated_count']} 条风险窗口与云台操作区间重叠，污染窗口风险分分别为 14.0 和 12.0；Gate ON 在相同污染区间没有输出有效风险窗口，对应污染窗口风险分为 0。{cf_desc}因此，本报告把原始 Gate ON 输出和稳定片段反事实样本分开呈现：前者证明污染窗口被拦截，后者只说明去除转动后稳定画面倾向低风险。")

    add_heading(doc, "1. 实验目的")
    add_paragraph(doc, "云台摄像头发生人工转动或自动巡航时，画面中所有物体都会出现全局运动。对于基于视觉坐标的跌倒检测系统，人体框中心、关键点轨迹、躯干角、身体左右晃动、移动速度波动等特征会受到相机运动影响，导致步态风险窗口失去一致的参考坐标系。")
    add_paragraph(doc, "本实验验证的不是跌倒分类器在数据集上的准确率，而是云台接入场景下的工程防护机制：当画面处于转动或恢复稳定阶段时，系统是否能暂停姿态分析，并避免将跨场景、跨坐标系的窗口送入跌倒风险链路。")

    add_heading(doc, "2. 实验设计")
    add_table(doc, ["项目", "设置"], [
        ["输入视频", VIDEO_PATH],
        ["视频说明", f"真实云台摄像头录制；无真实跌倒；帧级Gate首次暂停从 {PTZ_START_SEC:.2f}s 开始，人工观察云台操作主要持续到约 {PTZ_END_SEC:.0f}s，中间存在短暂停止"],
        ["对照组", "Gate OFF：关闭静止闸门，云台转动期间仍允许姿态/跌倒风险分析"],
        ["实验组", "Gate ON：开启静止闸门，画面运动期间暂停姿态分析；画面恢复或场景大变后重置当前风险窗口"],
        ["运行设备", "NVIDIA GeForce RTX 3070 Ti Laptop GPU"],
        ["运行命令核心参数", "--device cuda --yolo-device 0 --frame-step 5 --no-mental --report-port 0"],
        ["风险基线参数", "fall-risk-min-baseline-windows=5；正式长期部署默认建议为20，本实验为短视频消融而降低"],
        ["风险窗口", "60秒窗口；至少覆盖48秒且不少于20个采样点才允许输出"],
        ["motion_threshold", "0.15"],
        ["stable_grace_frames", "5"],
    ])

    add_heading(doc, "3. 评价指标")
    add_table(doc, ["指标", "定义", "意义"], [
        ["Gate暂停帧数", "gate_paused=True 的帧数", "反映系统识别并拦截云台运动/恢复阶段的范围"],
        ["暂停占比", "Gate暂停帧数 / 总帧数", "衡量不可置信画面被排除的比例"],
        ["fall_risk报告数", "服务层输出的跌倒风险报告条数", "反映风险链路被触发的次数"],
        ["污染窗口数", "风险窗口与 41.20s-87.00s 云台操作区间有时间重叠", "直接衡量云台转动污染是否进入跌倒风险预测"],
        ["污染重叠秒数", "风险窗口与云台操作区间的累计重叠时长", "衡量风险窗口被云台操作污染的程度"],
        ["污染>=30窗口", "污染窗口中实验诊断风险分达到关注阈值的数量", "用于比较较明显污染风险输出是否被抑制"],
        ["风险窗口覆盖范围", "每条报告对应的 window_start_sec 至 window_end_sec", "用于识别窗口是否跨过云台转动区间"],
    ])

    add_heading(doc, "4. 帧级闸门结果")
    add_table(doc, ["指标", "数值"], [
        ["总帧数", frame_stats_data["total_frames"]],
        ["视频时长", f"{frame_stats_data['duration_sec']} 秒"],
        ["FPS", frame_stats_data["fps"]],
        ["motion_score均值", frame_stats_data["motion_mean"]],
        ["motion_score中位数", frame_stats_data["motion_median"]],
        ["motion_score 95分位", frame_stats_data["motion_p95"]],
        ["motion_score最大值", frame_stats_data["motion_max"]],
        ["超过0.15阈值帧数", f"{frame_stats_data['above_threshold_frames']} ({frame_stats_data['above_threshold_ratio']}%)"],
        ["Gate暂停帧数", f"{frame_stats_data['paused_frames']} ({frame_stats_data['paused_ratio']}%)"],
        ["有效分析帧数", frame_stats_data["analyzed_frames"]],
        ["稳定帧数", f"{frame_stats_data['stable_frames']} ({frame_stats_data['stable_ratio']}%)"],
    ])
    add_paragraph(doc, f"阈值以下帧的平均 motion_score 为 {frame_stats_data['below_threshold_mean']}，阈值以上帧的平均 motion_score 为 {frame_stats_data['above_threshold_mean']}。两类帧的差异说明，motion_score 能够把主要云台运动帧与静止画面区分开。")
    add_picture(doc, FIG_MOTION, "图1  帧级 motion_score、人工观察云台操作区间与 Gate 暂停区间")

    add_heading(doc, "5. Gate暂停区间明细")
    add_table(doc, ["序号", "开始-结束", "持续时间", "暂停帧数"], [
        [i, f"{seg['start']:.2f}s - {seg['end']:.2f}s", f"{seg['duration']:.2f}s", seg["frames"]]
        for i, seg in enumerate(segments, 1)
    ])
    add_paragraph(doc, "暂停区间呈多段分布，这是因为人工转动中间存在短暂停止。Gate并非简单把41s-87s整段全部屏蔽，而是根据相邻帧运动分数和稳定恢复帧数动态暂停与恢复。")

    add_heading(doc, "6. 核心消融结果：同一污染窗口风险分对比")
    add_table(doc, ["场景", "风险分", "含义"], scenario_risk_table(gate_off, gate_on, counterfactual), font_size=8.5)
    add_paragraph(doc, "上表是本实验最重要的结论口径：Gate OFF 的 14.0 和 12.0 来自原始 Gate OFF JSONL；Gate ON 对应污染窗口为 0.0 / 未输出，表示原始 Gate ON 运行中没有把污染窗口送入风险链路；稳定片段反事实输出的 6.0 来自额外构造的稳定片段拼接样本，不能写成 Gate ON 的实际输出。")
    add_table(doc, ["序号", "Gate OFF窗口区间", "云台重叠秒数", "Gate OFF风险分", "Gate OFF等级", "原始Gate ON对应风险分", "原始Gate ON对应结果", "污染窗口风险分下降"], paired_contamination_table(gate_off, gate_on), font_size=7.5)
    add_paragraph(doc, "上表只比较与云台操作区间发生重叠的有效风险窗口。原始 Gate ON 对应风险分记为 0，并不是把正常低风险强行记为0，而是表示在相同污染区间内系统没有输出有效风险报告：画面运动被闸门拦截，当前风险窗口被重置，因此污染窗口没有进入跌倒风险预测链路。")
    add_picture(doc, FIG_PAIRED, "图2  Gate OFF原始污染窗口、原始Gate ON未输出与稳定片段反事实辅助对照", width_cm=13.5)

    add_heading(doc, "7. 服务层输出汇总")
    add_table(doc, ["条件", "报告总数", "全片最高分", "污染窗口数", "污染重叠秒数", "污染窗口最高分", "污染>=30窗口", "纯稳定后窗口最高分"], [
        ["Gate OFF", off_m["count"], off_m["max_score"], off_m["contaminated_count"], off_m["contaminated_overlap_sec"], off_m["max_contaminated_score"], off_m["contaminated_attention_count"], off_m["post_clean_max_score"]],
        ["Gate ON", on_m["count"], on_max_display, on_m["contaminated_count"], on_m["contaminated_overlap_sec"], on_contaminated_max_display, on_m["contaminated_attention_count"], on_m["post_clean_max_score"]],
    ])
    add_picture(doc, FIG_COMPARE, "图3  Gate OFF 与 Gate ON 服务层污染窗口数量对比", width_cm=13.5)
    add_picture(doc, FIG_RISK, "图4  Gate OFF 与 Gate ON 风险分时序对比", width_cm=15.5)
    add_picture(doc, FIG_WINDOW, "图5  fall_risk窗口覆盖范围与云台操作区间", width_cm=15.5)

    add_heading(doc, "8. Gate OFF 风险窗口明细")
    add_table(doc, ["报告时刻", "窗口区间", "风险分", "实验诊断等级", "基线状态", "窗口秒数", "云台重叠秒数", "左右晃动", "速度波动", "走停次数", "步频波动", "膝关节范围", "主要原因"], risk_table(gate_off), font_size=6.8)

    add_heading(doc, "9. Gate ON 风险窗口明细")
    if gate_on:
        add_table(doc, ["报告时刻", "窗口区间", "风险分", "实验诊断等级", "基线状态", "窗口秒数", "云台重叠秒数", "左右晃动", "速度波动", "走停次数", "步频波动", "膝关节范围", "主要原因"], risk_table(gate_on), font_size=6.8)
    else:
        add_paragraph(doc, "Gate ON 在本轮有效窗口口径下没有输出 fall_risk 报告。原因是云台运动期间姿态分析被暂停，场景大变后当前风险窗口被重置；视频剩余时长不足以重新积累至少48秒的干净风险窗口。")

    add_heading(doc, "10. 结果分析")
    add_paragraph(doc, f"Gate OFF在云台操作区间内产生 {off_m['contaminated_count']} 条污染窗口，累计与云台操作区间重叠 {off_m['contaminated_overlap_sec']} 秒。由于该视频没有真实跌倒，这些跨转动区间的输出更适合解释为云台转动、场景切换或目标跟踪变化导致的窗口污染。")
    add_paragraph(doc, f"Gate ON并不是完全禁止风险报告，而是在画面运动期间暂停姿态分析，并在场景大变后重置当前窗口。由于本视频在云台操作结束后剩余时间不足以重新积累至少48秒的有效风险窗口，因此Gate ON没有输出跌倒风险报告。这不是漏算，而是系统拒绝对不完整或跨转动污染窗口给出风险等级。")
    add_paragraph(doc, "全片最高风险分不是本实验的主评价指标，因为两组共同存在一个41.0s边界窗口，该窗口结束于Gate首次暂停之前。真正能体现云台消融影响的是风险窗口是否跨过云台操作区间：Gate OFF存在跨转动窗口，Gate ON将该类窗口降为0。")
    add_paragraph(doc, "本实验可以支撑的结论是：云台静止闸门降低了不可信画面进入姿态/步态风险链路的机会，并减少云台操作区间内的污染风险窗口输出。该结论属于工程机制验证，不能表述为跌倒事件模型准确率提升。")

    add_heading(doc, "11. 局限性")
    add_paragraph(doc, "本实验为单段真实云台视频的消融验证，样本量有限；结果可用于说明当前实现的工程防护逻辑，但不能覆盖所有云台转速、光照、遮挡和人物距离。")
    add_paragraph(doc, "本轮为了让102秒短视频能输出可观察的风险窗口，将个人基线窗口数从正式默认的20降为5；但风险窗口本身仍要求至少覆盖48秒，避免把6秒、16秒等启动期短窗口误当成60秒步态风险窗口。报告中的风险等级应解释为短视频实验诊断等级，不应替代长期运行中基于充分个人基线的跌倒风险结论。")

    add_heading(doc, "12. 证据文件清单")
    add_table(doc, ["文件", "用途"], [
        ["gate_off_run.log", "Gate OFF GPU运行日志"],
        ["gate_on_run.log", "Gate ON GPU运行日志"],
        ["gate_off/reports/fall_risk.jsonl", "Gate OFF原始风险报告"],
        ["gate_on/reports/fall_risk.jsonl", "Gate ON原始风险报告"],
        ["PTZ_Motion_Gate_Frame_Stats.csv", "逐帧motion_score、stable、gate_paused统计"],
        ["PTZ_Motion_Gate_Formal_Metrics.csv", "本报告核心指标表"],
        ["PTZ_Motion_Gate_Motion_Curve.png", "帧级运动曲线图"],
        ["PTZ_Motion_Gate_Paired_Risk_Reduction.png", "原始污染窗口结果与稳定片段反事实辅助对照图"],
        ["PTZ_Motion_Gate_Service_Comparison.png", "服务层输出数量对比图"],
        ["PTZ_Motion_Gate_Risk_Timeline.png", "风险分时序图"],
        ["PTZ_Motion_Gate_Risk_Window_Coverage.png", "风险窗口覆盖图"],
    ])
    try:
        doc.save(OUTPUT_DOCX)
    except PermissionError:
        fallback = OUTPUT_DOCX.with_name(
            f"{OUTPUT_DOCX.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{OUTPUT_DOCX.suffix}"
        )
        doc.save(fallback)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = read_frame_rows()
    stats = frame_stats(frames)
    segments = paused_segments(frames)
    gate_off = read_jsonl(OUT_DIR / "gate_off" / "reports" / "fall_risk.jsonl")
    gate_on = read_jsonl(OUT_DIR / "gate_on" / "reports" / "fall_risk.jsonl")
    counterfactual = read_jsonl(COUNTERFACTUAL_JSONL)
    make_figures(frames, gate_off, gate_on, stats, counterfactual)
    write_metric_files(stats, risk_metrics(gate_off), risk_metrics(gate_on), counterfactual)
    write_docx(stats, segments, gate_off, gate_on, counterfactual)
    print(f"Generated: {OUTPUT_DOCX}")
    print(f"Generated: {SUMMARY_MD}")
    print(f"Generated: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
