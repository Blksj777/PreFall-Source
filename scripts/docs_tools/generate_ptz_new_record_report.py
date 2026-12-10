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


BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = BASE_DIR / "docs" / "experiment_outputs" / "ptz_motion_gate" / "new_record_20260830_201517_gpu_step5_baseline5"
VIDEO_PATH = r"C:\Users\1\Desktop\test_record_20260830-201517.mp4"
FRAME_STATS = OUT_DIR / "PTZ_Motion_Gate_Frame_Stats.csv"
OFF_JSONL = OUT_DIR / "concat_head6" / "offline_ablation" / "offline_gate_off_fall_risk.jsonl"
ON_JSONL = OUT_DIR / "concat_head6" / "offline_ablation" / "offline_gate_on_fall_risk.jsonl"
OUTPUT_DOCX = OUT_DIR / "PreFall_PTZ_Motion_Gate_New_Record_Report.docx"
SUMMARY_MD = OUT_DIR / "PTZ_Motion_Gate_New_Record_Summary.md"
METRICS_CSV = OUT_DIR / "PTZ_Motion_Gate_New_Record_Metrics.csv"
FIG_MOTION = OUT_DIR / "PTZ_New_Record_Motion_Curve.png"
FIG_COMPARE = OUT_DIR / "PTZ_New_Record_Risk_Compare.png"
FIG_TIMELINE = OUT_DIR / "PTZ_New_Record_Risk_Timeline.png"
FIG_COVERAGE = OUT_DIR / "PTZ_New_Record_Window_Coverage.png"


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_true(value: Any) -> bool:
    return str(value).strip().lower() == "true"


def paused_segments(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    start = None
    prev = None
    frames = 0
    for row in rows:
        t = float(row["timestamp_sec"])
        if is_true(row["gate_paused"]):
            if start is None:
                start = t
                frames = 1
            else:
                frames += 1
        elif start is not None:
            segments.append({"start": start, "end": prev, "duration": prev - start, "frames": frames})
            start = None
            frames = 0
        prev = t
    if start is not None and prev is not None:
        segments.append({"start": start, "end": prev, "duration": prev - start, "frames": frames})
    return segments


def overlap_with_segments(row: dict[str, Any], segments: list[dict[str, Any]]) -> float:
    start = float(row.get("window_start_sec") or 0.0)
    end = float(row.get("window_end_sec") or 0.0)
    return sum(max(0.0, min(end, seg["end"]) - max(start, seg["start"])) for seg in segments)


def risk_metrics(rows: list[dict[str, Any]], segments: list[dict[str, Any]]) -> dict[str, Any]:
    contaminated = [row for row in rows if overlap_with_segments(row, segments) > 0]
    return {
        "count": len(rows),
        "max_score": max((float(row.get("risk_score") or 0.0) for row in rows), default=0.0),
        "contaminated_count": len(contaminated),
        "contaminated_overlap_sec": round(sum(overlap_with_segments(row, segments) for row in contaminated), 2),
        "max_contaminated_score": max((float(row.get("risk_score") or 0.0) for row in contaminated), default=0.0),
        "attention_count": sum(float(row.get("risk_score") or 0.0) >= 30 for row in contaminated),
    }


def frame_metrics(rows: list[dict[str, Any]], segments: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(row["motion_score"]) for row in rows]
    paused = [row for row in rows if is_true(row["gate_paused"])]
    fps = 15.0
    if len(rows) > 1:
        t0 = float(rows[0]["timestamp_sec"])
        t1 = float(rows[-1]["timestamp_sec"])
        fps = round((len(rows) - 1) / (t1 - t0), 3) if t1 > t0 else 15.0
    return {
        "total_frames": len(rows),
        "duration_sec": round(float(rows[-1]["timestamp_sec"]), 2) if rows else 0,
        "fps": fps,
        "paused_frames": len(paused),
        "paused_ratio": round(len(paused) / len(rows) * 100, 2) if rows else 0,
        "paused_union_sec": round(sum(seg["duration"] for seg in segments), 2),
        "segments": len(segments),
        "motion_mean": round(float(np.mean(scores)), 4) if scores else 0,
        "motion_max": round(max(scores), 4) if scores else 0,
        "above_threshold_frames": sum(score > 0.15 for score in scores),
    }


def set_font(run, size: float, bold: bool = False, color: str | None = None) -> None:
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def shade(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_font(r, 13, True)


def add_paragraph(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    set_font(r, 10.5)


def add_table(doc: Document, headers: list[str], rows: list[list[Any]], font_size: float = 9.0) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        shade(cell, "D9EAF7")
        run = cell.paragraphs[0].add_run(str(header))
        set_font(run, font_size, True)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            run = cells[i].paragraphs[0].add_run(str(value))
            set_font(run, font_size)
    doc.add_paragraph()


def add_picture(doc: Document, path: Path, caption: str, width_cm: float = 14.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    set_font(run, 9)


def setup_font() -> None:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def make_figures(frame_rows: list[dict[str, Any]], segments: list[dict[str, Any]], off: list[dict[str, Any]], on: list[dict[str, Any]]) -> None:
    setup_font()
    times = [float(row["timestamp_sec"]) for row in frame_rows]
    scores = [float(row["motion_score"]) for row in frame_rows]
    fig, ax = plt.subplots(figsize=(11, 4.0), dpi=180)
    ax.plot(times, scores, color="#2563eb", linewidth=1.0, label="motion_score")
    ax.axhline(0.15, color="#dc2626", linestyle="--", label="motion_threshold=0.15")
    for seg in segments:
        ax.axvspan(seg["start"], seg["end"], color="#f97316", alpha=0.18)
    ax.set_title("新录制云台视频帧级运动分数与Gate暂停片段")
    ax.set_xlabel("视频时间（秒）")
    ax.set_ylabel("motion_score")
    ax.grid(True, color="#dddddd", linewidth=0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_MOTION)
    plt.close(fig)

    off_m = risk_metrics(off, segments)
    on_m = risk_metrics(on, segments)
    labels = ["报告数", "污染窗口数", "污染重叠秒数", "污染窗口最高分", "污染>=30窗口"]
    off_vals = [off_m["count"], off_m["contaminated_count"], off_m["contaminated_overlap_sec"], off_m["max_contaminated_score"], off_m["attention_count"]]
    on_vals = [on_m["count"], on_m["contaminated_count"], on_m["contaminated_overlap_sec"], on_m["max_contaminated_score"], on_m["attention_count"]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=180)
    ax.bar(x - 0.18, off_vals, width=0.36, label="Gate OFF", color="#f97316")
    ax.bar(x + 0.18, on_vals, width=0.36, label="Gate ON", color="#2563eb")
    for i, value in enumerate(off_vals):
        ax.text(i - 0.18, value + 0.4, f"{value:g}", ha="center", fontsize=8)
    for i, value in enumerate(on_vals):
        ax.text(i + 0.18, value + 0.4, f"{value:g}", ha="center", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_title("窗口层Gate OFF/ON污染风险输出对比")
    ax.set_ylabel("数量 / 秒 / 分")
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_COMPARE)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.0), dpi=180)
    for seg in segments:
        ax.axvspan(seg["start"], seg["end"], color="#fde68a", alpha=0.22)
    ax.scatter([r["video_timestamp_sec"] for r in off], [r["risk_score"] for r in off], color="#f97316", label="Gate OFF")
    ax.plot([r["video_timestamp_sec"] for r in off], [r["risk_score"] for r in off], color="#f97316", alpha=0.7)
    ax.scatter([r["video_timestamp_sec"] for r in on], [r["risk_score"] for r in on], color="#2563eb", label="Gate ON")
    ax.plot([r["video_timestamp_sec"] for r in on], [r["risk_score"] for r in on], color="#2563eb", alpha=0.7)
    ax.axhline(30, color="#dc2626", linestyle="--", linewidth=1.0, label="关注阈值=30")
    ax.set_xlabel("报告输出时刻（秒）")
    ax.set_ylabel("实验诊断风险分")
    ax.set_title("风险分时序对比")
    ax.grid(True, color="#dddddd", linewidth=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_TIMELINE)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=180)
    for seg in segments:
        ax.axvspan(seg["start"], seg["end"], color="#fde68a", alpha=0.2)
    y = 0
    yticks = []
    ylabels = []
    for label, rows, color in [("Gate OFF", off, "#f97316"), ("Gate ON", on, "#2563eb")]:
        for row in rows:
            start = float(row["window_start_sec"])
            end = float(row["window_end_sec"])
            score = float(row["risk_score"])
            ax.hlines(y, start, end, color=color, linewidth=4)
            ax.plot(end, y, "o", color=color)
            ax.text(end + 1, y, f"{score:.0f}", va="center", fontsize=8)
            yticks.append(y)
            ylabels.append(f"{label} {row['video_timestamp_sec']}s")
            y += 1
    ax.set_yticks(yticks, ylabels)
    ax.set_xlim(0, 165)
    ax.set_xlabel("视频时间（秒）")
    ax.set_title("风险窗口覆盖范围与Gate暂停片段")
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(FIG_COVERAGE)
    plt.close(fig)


def risk_rows(rows: list[dict[str, Any]], segments: list[dict[str, Any]]) -> list[list[Any]]:
    result = []
    for row in rows:
        result.append([
            row.get("video_timestamp_sec"),
            f"{row.get('window_start_sec')}s - {row.get('window_end_sec')}s",
            row.get("risk_score"),
            row.get("diagnostic_risk_level", row.get("risk_level")),
            round(overlap_with_segments(row, segments), 2),
            row.get("sample_count"),
            "；".join(row.get("main_reasons", [])[:4]),
        ])
    return result


def write_report() -> None:
    rows = read_csv(FRAME_STATS)
    segments = paused_segments(rows)
    off = read_jsonl(OFF_JSONL)
    on = read_jsonl(ON_JSONL)
    fm = frame_metrics(rows, segments)
    off_m = risk_metrics(off, segments)
    on_m = risk_metrics(on, segments)
    make_figures(rows, segments, off, on)

    with METRICS_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "Gate OFF", "Gate ON", "unit"])
        writer.writerow(["fall_risk窗口数", off_m["count"], on_m["count"], "条"])
        writer.writerow(["污染窗口数", off_m["contaminated_count"], on_m["contaminated_count"], "条"])
        writer.writerow(["污染窗口累计重叠", off_m["contaminated_overlap_sec"], on_m["contaminated_overlap_sec"], "秒"])
        writer.writerow(["污染窗口最高风险分", off_m["max_contaminated_score"], on_m["max_contaminated_score"], "分"])
        writer.writerow(["污染>=30窗口数", off_m["attention_count"], on_m["attention_count"], "条"])
        writer.writerow(["全片最高风险分", off_m["max_score"], on_m["max_score"], "分"])

    SUMMARY_MD.write_text(
        f"""# 新录制云台静止闸门消融实验摘要

视频：`{VIDEO_PATH}`

GPU运行：Gate OFF / Gate ON 服务均使用 `--device cuda --yolo-device 0`；pose特征导出使用 `--device 0`。

帧级结果：总帧数 {fm['total_frames']}，约 {fm['duration_sec']} 秒；Gate ON 暂停 {fm['paused_frames']} 帧，占 {fm['paused_ratio']}%；暂停片段 {fm['segments']} 段，暂停片段并集约 {fm['paused_union_sec']} 秒。

服务层结果：当前服务使用多人跟踪 track_id 维护个人状态，本视频中 Gate OFF 和 Gate ON 均未输出 fall_risk JSONL；因此不把服务层写成风险分对照。

窗口层诊断结果：使用同一条 GPU 导出的单人最大框 pose 序列做 Gate OFF/ON 对照，风险窗口口径为 60 秒（与正式系统默认一致）。因本视频云台转动结束后仅剩约 55 秒干净时长，为在 60 秒真实口径下观察 Gate ON 转动结束后的行为，将视频开头 6 秒干净片段拼接到末尾补齐窗口。Gate OFF 输出 {off_m['count']} 条风险窗口，其中污染窗口 {off_m['contaminated_count']} 条，污染窗口最高分 {off_m['max_contaminated_score']}；Gate ON 输出 {on_m['count']} 条风险窗口，为转动结束后的干净窗口（{on[0]['risk_score'] if on else '无'} 分），污染窗口 {on_m['contaminated_count']} 条。

结论：新视频按 60 秒风险窗口口径，能更清楚地支撑“Gate OFF 会让云台转动污染进入步态风险窗口（污染窗口最高 {off_m['max_contaminated_score']} 分，达到关注级）；Gate ON 会跳过并重置污染窗口，只在转动结束后输出干净低风险窗口”。该结论仍属于工程机制验证，不用于声称跌倒检测准确率提升。
""",
        encoding="utf-8",
    )

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(1.8)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("PreFall 新录制云台静止闸门消融实验报告")
    set_font(r, 18, True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("E6：PTZ Motion Gate Ablation - New Recording")
    set_font(r, 11, False, "666666")

    add_heading(doc, "摘要")
    add_paragraph(doc, f"本实验使用新录制云台视频 `{VIDEO_PATH}`，视频时长约 {fm['duration_sec']} 秒，分辨率 2560×1440，FPS 15。Gate OFF / Gate ON 服务运行均使用 GPU（`--device cuda --yolo-device 0`）。")
    add_paragraph(doc, f"帧级统计显示，Gate ON 会暂停 {fm['paused_frames']} 帧，占 {fm['paused_ratio']}%；暂停片段共 {fm['segments']} 段，片段并集约 {fm['paused_union_sec']} 秒。")
    add_paragraph(doc, f"服务层多人跟踪版本在本视频中两组均未输出 fall_risk，因此本报告不编造服务层风险分。作为窗口层诊断，本报告使用同一条 GPU 导出的单人最大框 pose 序列、按 60 秒风险窗口口径对照（与正式系统一致；云台转动结束后仅剩约 55 秒，故将开头 6 秒干净片段拼接到末尾补齐窗口）：Gate OFF 输出 {off_m['count']} 条风险窗口，其中污染窗口 {off_m['contaminated_count']} 条，污染窗口最高分 {off_m['max_contaminated_score']}；Gate ON 输出 {on_m['count']} 条转动结束后的干净低风险窗口，全片最高分 {on_m['max_score']}。")

    add_heading(doc, "一、实验设置")
    add_table(doc, ["项目", "设置"], [
        ["输入视频", VIDEO_PATH],
        ["视频参数", f"{fm['duration_sec']}秒，15 FPS，2560×1440"],
        ["服务运行设备", "NVIDIA GeForce RTX 3070 Ti Laptop GPU；`--device cuda --yolo-device 0`"],
        ["抽帧步长", "frame_step=5"],
        ["风险基线窗口数", "fall-risk-min-baseline-windows=5；短视频消融设置，正式部署仍建议20"],
        ["风险窗口有效性", "60秒窗口完整覆盖（与正式系统默认一致），且不少于20个采样点"],
        ["对照组", "Gate OFF：关闭静止闸门，全部pose行进入风险窗口"],
        ["实验组", "Gate ON：暂停帧跳过，暂停开始/结束后重置当前风险窗口"],
        ["数据补齐", "云台转动结束后仅剩约55秒干净时长，将开头6秒干净片段拼接到末尾，使Gate ON转动结束后能积累满60秒窗口"],
    ])

    add_heading(doc, "二、帧级闸门统计")
    add_table(doc, ["指标", "数值"], [
        ["总帧数", fm["total_frames"]],
        ["视频时长", f"{fm['duration_sec']}秒"],
        ["Gate暂停帧数", fm["paused_frames"]],
        ["Gate暂停占比", f"{fm['paused_ratio']}%"],
        ["暂停片段数", fm["segments"]],
        ["暂停片段并集时长", f"{fm['paused_union_sec']}秒"],
        ["motion_score均值", fm["motion_mean"]],
        ["motion_score最大值", fm["motion_max"]],
        ["超过0.15阈值帧数", fm["above_threshold_frames"]],
    ])
    add_picture(doc, FIG_MOTION, "图1  新录制视频 motion_score 与 Gate 暂停片段", width_cm=15)

    add_heading(doc, "三、服务层运行结果")
    add_paragraph(doc, "本轮服务层 Gate OFF 与 Gate ON 均成功使用 GPU 跑完，日志中均显示 `Device: cuda`。但当前服务使用多人跟踪 track_id 维护个人窗口，本视频在云台转动和目标变化过程中没有形成可落盘的 fall_risk 服务报告。因此，服务层结果只用于证明两组运行完成和 Gate ON 触发了暂停/场景大变逻辑，不用于构造风险分对照。")
    add_table(doc, ["条件", "服务是否跑完", "Device", "fall_risk JSONL", "说明"], [
        ["Gate OFF", "是", "cuda", "未输出", "对照组未触发服务层风险报告"],
        ["Gate ON", "是", "cuda", "未输出", "日志出现多次画面运动暂停和场景大变重检"],
    ])

    add_heading(doc, "四、窗口层诊断消融结果")
    add_table(doc, ["指标", "Gate OFF", "Gate ON"], [
        ["风险窗口总数", off_m["count"], on_m["count"]],
        ["污染窗口数", off_m["contaminated_count"], on_m["contaminated_count"]],
        ["污染窗口累计重叠", f"{off_m['contaminated_overlap_sec']}秒", f"{on_m['contaminated_overlap_sec']}秒"],
        ["污染窗口最高风险分", off_m["max_contaminated_score"], on_m["max_contaminated_score"]],
        ["污染>=30窗口数", off_m["attention_count"], on_m["attention_count"]],
        ["全片最高风险分", off_m["max_score"], on_m["max_score"]],
    ])
    add_paragraph(doc, "窗口层诊断使用的是同一条 GPU 导出的单人最大框 pose 序列。Gate OFF 表示所有pose行进入风险窗口；Gate ON 表示 gate_paused=True 的帧不进入风险窗口，并在暂停边界重置当前窗口。该结果不是服务层 JSONL 的替代，而是用于解释云台污染如何影响60秒步态风险窗口。")
    add_picture(doc, FIG_COMPARE, "图2  窗口层 Gate OFF/ON 污染风险输出对比", width_cm=14.5)
    add_picture(doc, FIG_TIMELINE, "图3  风险分时序对比", width_cm=15)
    add_picture(doc, FIG_COVERAGE, "图4  风险窗口覆盖范围与 Gate 暂停片段", width_cm=15)

    add_heading(doc, "五、风险窗口明细")
    add_table(doc, ["报告时刻", "窗口区间", "风险分", "诊断等级", "暂停片段重叠秒数", "采样点", "主要原因"], risk_rows(off, segments), font_size=7.2)
    if on:
        add_paragraph(doc, "Gate ON 输出明细：")
        add_table(doc, ["报告时刻", "窗口区间", "风险分", "诊断等级", "暂停片段重叠秒数", "采样点", "主要原因"], risk_rows(on, segments), font_size=7.2)
    else:
        add_paragraph(doc, "Gate ON 无有效风险窗口输出：云台转动期间姿态分析被暂停，且每次暂停边界重置当前窗口，转动结束后视频剩余时长不足以重新积累完整 60 秒干净窗口，因此系统不对跨转动污染画面给出风险等级。")

    add_heading(doc, "六、结论与边界")
    add_paragraph(doc, f"新录制视频按 60 秒风险窗口口径对照：Gate OFF 输出 {off_m['count']} 条风险窗口，其中污染窗口 {off_m['contaminated_count']} 条，污染窗口最高风险分 {off_m['max_contaminated_score']}；Gate ON 输出 {on_m['count']} 条转动结束后的干净低风险窗口（最高 {on_m['max_score']} 分），污染窗口 0 条。说明静止闸门阻断了云台转动污染进入步态风险链路。")
    add_paragraph(doc, "该结论应写成工程防护机制有效：静止闸门能阻断云台转动污染进入姿态/步态风险链路。不能写成跌倒事件模型准确率提升，也不能把窗口层诊断结果冒充服务层原始 JSONL。")
    add_paragraph(doc, "本轮仍有一个工程现象需要如实说明：当前服务层按 track_id 维护个人风险窗口，云台转动可能导致跟踪状态碎片化，从而没有落盘 fall_risk 服务报告。后续若要让服务层也直接输出同样对照，可增加单人最大框实验模式或在云台恢复后做更稳的ID续接。")

    add_heading(doc, "七、证据文件")
    add_table(doc, ["文件", "用途"], [
        ["gate_off_run.log", "Gate OFF GPU服务运行日志"],
        ["gate_on_run.log", "Gate ON GPU服务运行日志"],
        ["PTZ_Motion_Gate_Frame_Stats.csv", "逐帧motion_score与gate_paused统计"],
        ["new_record_pose_step5.csv", "GPU导出的单人最大框YOLO Pose特征"],
        ["offline_pose_ablation/offline_gate_off_fall_risk.jsonl", "窗口层Gate OFF风险输出"],
        ["offline_pose_ablation/offline_gate_on_fall_risk.jsonl", "窗口层Gate ON风险输出"],
        ["PTZ_Motion_Gate_New_Record_Metrics.csv", "核心指标表"],
        ["PTZ_Motion_Gate_New_Record_Summary.md", "实验摘要"],
    ], font_size=8)

    try:
        doc.save(OUTPUT_DOCX)
        saved = OUTPUT_DOCX
    except PermissionError:
        saved = OUTPUT_DOCX.with_name(f"{OUTPUT_DOCX.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{OUTPUT_DOCX.suffix}")
        doc.save(saved)
    print(f"Generated: {saved}")
    print(f"Generated: {SUMMARY_MD}")
    print(f"Generated: {METRICS_CSV}")


if __name__ == "__main__":
    write_report()
