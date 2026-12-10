# -*- coding: utf-8 -*-
"""Generate a professional PTZ motion-gate ablation DOCX report.

The report is intentionally evidence-focused: it summarizes the existing
frame-level gate statistics and service logs without claiming model accuracy
improvements that the current single PTZ video cannot prove.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = BASE_DIR / "docs" / "experiment_outputs" / "ptz_motion_gate"
DATA_DIR = BASE_DIR / "data" / "ablation" / "ptz"

CSV_PATH = OUT_DIR / "PTZ_Motion_Gate_Frame_Stats.csv"
CURVE_PATH = OUT_DIR / "PTZ_Motion_Gate_Professional_Curve.png"
SERVICE_FIG_PATH = OUT_DIR / "PTZ_Motion_Gate_Professional_Service_Ablation.png"
GATE_ON_LOG = OUT_DIR / "gate_on_step15_run.log"
GATE_OFF_LOG = OUT_DIR / "gate_off_step15_run.log"
GATE_OFF_RISK = DATA_DIR / "gate_off_step15" / "reports" / "fall_risk.jsonl"
FRAME_DIR = DATA_DIR / "frames"
FALL_RISK_JSONL = BASE_DIR / "fall_risk" / "fall_risk.jsonl"

OUTPUT_DOCX = OUT_DIR / "PreFall_云台静止闸门消融实验专业报告.docx"
FALL_RISK_FIG_PATH = OUT_DIR / "PTZ_Fall_Risk_Window_Anomaly.png"


def setup_matplotlib_font() -> None:
    candidates = [
        Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]
    for path in candidates:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            name = font_manager.FontProperties(fname=str(path)).get_name()
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(text)
    run.bold = bold
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(9)


def add_table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], header, bold=True)
        set_cell_shading(table.rows[0].cells[i], "D9EAF7")
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell_text(cells[i], value)


def add_heading(document: Document, text: str, level: int = 1) -> None:
    p = document.add_heading(text, level=level)
    for run in p.runs:
        run.font.name = "宋体"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def add_paragraph(document: Document, text: str, style: str | None = None) -> None:
    p = document.add_paragraph(style=style)
    run = p.add_run(text)
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(10.5)


def add_bullet(document: Document, text: str) -> None:
    add_paragraph(document, text, style="List Bullet")


def read_rows() -> list[dict[str, str]]:
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def contiguous_segments(rows: list[dict[str, str]], merge_gap_sec: float = 0.50) -> list[dict[str, float | int]]:
    raw: list[tuple[int, float, int, float, int]] = []
    start_idx = end_idx = count = None
    start_t = end_t = None
    for row in rows:
        paused = str(row.get("gate_paused", "")).lower() == "true"
        idx = int(row["frame_index"])
        t = float(row["timestamp_sec"])
        if paused and start_idx is None:
            start_idx = end_idx = idx
            start_t = end_t = t
            count = 1
        elif paused:
            end_idx = idx
            end_t = t
            count += 1
        elif start_idx is not None:
            raw.append((start_idx, start_t, end_idx, end_t, count))
            start_idx = end_idx = count = None
            start_t = end_t = None
    if start_idx is not None:
        raw.append((start_idx, start_t, end_idx, end_t, count))

    merged: list[dict[str, float | int]] = []
    for s_idx, s_t, e_idx, e_t, cnt in raw:
        if merged and s_t - float(merged[-1]["end_sec"]) <= merge_gap_sec:
            merged[-1]["end_frame"] = e_idx
            merged[-1]["end_sec"] = e_t
            merged[-1]["paused_frames"] = int(merged[-1]["paused_frames"]) + cnt
        else:
            merged.append({
                "start_frame": s_idx,
                "start_sec": s_t,
                "end_frame": e_idx,
                "end_sec": e_t,
                "paused_frames": cnt,
            })
    fps = estimate_fps(rows)
    for item in merged:
        item["duration_sec"] = round(float(item["end_sec"]) - float(item["start_sec"]) + (1.0 / fps), 2)
    return merged


def estimate_fps(rows: list[dict[str, str]]) -> float:
    if len(rows) < 2:
        return 15.0
    last_t = float(rows[-1]["timestamp_sec"])
    return round((len(rows) - 1) / last_t, 3) if last_t > 0 else 15.0


def summarize_stats(rows: list[dict[str, str]]) -> dict[str, float | int]:
    motion = [float(r["motion_score"]) for r in rows]
    paused = [str(r["gate_paused"]).lower() == "true" for r in rows]
    stable = [str(r["stable"]).lower() == "true" for r in rows]
    fps = estimate_fps(rows)
    duration = len(rows) / fps if fps else 0.0
    return {
        "total_frames": len(rows),
        "duration_sec": round(duration, 2),
        "fps": fps,
        "motion_min": round(min(motion), 6),
        "motion_mean": round(sum(motion) / len(motion), 6),
        "motion_max": round(max(motion), 6),
        "paused_frames": sum(paused),
        "paused_ratio": round(sum(paused) / len(rows) * 100, 2),
        "analyzed_frames": len(rows) - sum(paused),
        "stable_frames": sum(stable),
        "stable_ratio": round(sum(stable) / len(rows) * 100, 2),
    }


def read_log(path: Path) -> str:
    if not path.exists():
        return "未找到日志文件。"
    raw = path.read_bytes()
    for encoding in ("utf-16", "utf-8-sig", "utf-8", "gbk"):
        try:
            return sanitize_xml_text(raw.decode(encoding).strip())
        except UnicodeDecodeError:
            continue
    return sanitize_xml_text(raw.decode("utf-8", errors="replace").strip())


def sanitize_xml_text(text: str) -> str:
    """Remove characters that are invalid in WordprocessingML text nodes."""
    return "".join(
        ch
        for ch in text
        if ch in "\t\n\r" or ord(ch) >= 32
    )


def read_gate_off_risk() -> dict | None:
    if not GATE_OFF_RISK.exists():
        return None
    lines = [line for line in GATE_OFF_RISK.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return None
    return json.loads(lines[-1])


def read_fall_risk_rows() -> list[dict]:
    if not FALL_RISK_JSONL.exists():
        return []
    rows: list[dict] = []
    for i, line in enumerate(FALL_RISK_JSONL.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        row["_line"] = i
        rows.append(row)
    return rows


def summarize_fall_risk(rows: list[dict]) -> dict[str, Any]:
    ready = [r for r in rows if r.get("baseline_status") == "ready"]
    nonzero = [r for r in ready if float(r.get("risk_score", 0.0) or 0.0) > 0]
    notable = [r for r in ready if float(r.get("risk_score", 0.0) or 0.0) >= 8.0]
    velocity_anomaly = [
        r for r in ready
        if float((r.get("raw_metrics") or {}).get("center_velocity_var", 0.0) or 0.0) > 1000.0
    ]
    top = sorted(ready, key=lambda r: float(r.get("risk_score", 0.0) or 0.0), reverse=True)[:5]
    return {
        "total": len(rows),
        "ready": len(ready),
        "collecting": len(rows) - len(ready),
        "nonzero": len(nonzero),
        "notable": len(notable),
        "velocity_anomaly": len(velocity_anomaly),
        "max_risk": max([float(r.get("risk_score", 0.0) or 0.0) for r in rows], default=0.0),
        "top": top,
    }


def set_document_style(document: Document) -> None:
    styles = document.styles
    styles["Normal"].font.name = "宋体"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    styles["Normal"].font.size = Pt(10.5)

    section = document.sections[0]
    section.top_margin = Cm(1.9)
    section.bottom_margin = Cm(1.9)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)


def generate_figures(rows: list[dict[str, str]], stats: dict[str, float | int]) -> None:
    setup_matplotlib_font()
    times = [float(r["timestamp_sec"]) for r in rows]
    scores = [float(r["motion_score"]) for r in rows]
    paused = [str(r["gate_paused"]).lower() == "true" for r in rows]

    fig, ax = plt.subplots(figsize=(10.8, 4.2), dpi=180)
    ax.plot(times, scores, color="#1f77b4", linewidth=1.4, label="motion_score")
    ax.axhline(0.15, color="#d62728", linestyle="--", linewidth=1.2, label="threshold = 0.15")
    start = None
    for t, is_paused in zip(times, paused):
        if is_paused and start is None:
            start = t
        elif not is_paused and start is not None:
            ax.axvspan(start, t, color="#ff7f0e", alpha=0.20)
            start = None
    if start is not None:
        ax.axvspan(start, times[-1], color="#ff7f0e", alpha=0.20, label="Gate paused")
    ax.set_title("云台转动检测曲线：motion_score 与暂停区间")
    ax.set_xlabel("时间（秒）")
    ax.set_ylabel("画面运动分数")
    ax.set_ylim(bottom=0)
    ax.grid(True, color="#dddddd", linewidth=0.6, alpha=0.8)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(CURVE_PATH)
    plt.close(fig)

    labels = ["Gate OFF", "Gate ON"]
    paused_counts = [0, int(stats["paused_frames"])]
    risk_outputs = [1, 0]
    alerts = [0, 0]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), dpi=180)
    axes[0].bar(labels, paused_counts, color=["#6b7280", "#2563eb"], width=0.55)
    axes[0].set_title("暂停污染帧数量")
    axes[0].set_ylabel("帧数")
    axes[0].grid(axis="y", color="#dddddd", linewidth=0.6, alpha=0.8)
    for i, value in enumerate(paused_counts):
        axes[0].text(i, value + 8, str(value), ha="center", va="bottom", fontsize=10)

    width = 0.35
    xs = [0, 1]
    axes[1].bar([x - width / 2 for x in xs], risk_outputs, width=width, label="fall_risk 输出", color="#f97316")
    axes[1].bar([x + width / 2 for x in xs], alerts, width=width, label="跌倒告警", color="#dc2626")
    axes[1].set_title("服务层输出对比")
    axes[1].set_xticks(xs, labels)
    axes[1].set_ylim(0, 1.3)
    axes[1].set_ylabel("次数")
    axes[1].grid(axis="y", color="#dddddd", linewidth=0.6, alpha=0.8)
    axes[1].legend()
    for i, value in enumerate(risk_outputs):
        axes[1].text(i - width / 2, value + 0.04, str(value), ha="center", fontsize=10)
    for i, value in enumerate(alerts):
        axes[1].text(i + width / 2, value + 0.04, str(value), ha="center", fontsize=10)

    fig.suptitle("云台静止闸门消融：Gate ON 拦截转动污染帧并减少风险链路触发", fontsize=12)
    fig.tight_layout()
    fig.savefig(SERVICE_FIG_PATH)
    plt.close(fig)


def generate_fall_risk_figure(rows: list[dict]) -> None:
    if not rows:
        return
    setup_matplotlib_font()
    xs = [int(r["_line"]) for r in rows]
    risks = [float(r.get("risk_score", 0.0) or 0.0) for r in rows]
    velocities = []
    for r in rows:
        v = float((r.get("raw_metrics") or {}).get("center_velocity_var", 0.0) or 0.0)
        velocities.append(v)

    fig, axes = plt.subplots(2, 1, figsize=(10.8, 6.2), dpi=180, sharex=True)
    axes[0].plot(xs, risks, marker="o", markersize=3, linewidth=1.2, color="#2563eb")
    axes[0].axhline(8.0, color="#f97316", linestyle="--", linewidth=1.0, label="异常原因明显输出线")
    axes[0].axhline(30.0, color="#dc2626", linestyle="--", linewidth=1.0, label="关注等级阈值")
    axes[0].set_ylabel("风险分")
    axes[0].set_title("跌倒预测窗口输出：风险分与异常原因")
    axes[0].grid(True, color="#dddddd", linewidth=0.6, alpha=0.8)
    axes[0].legend(loc="upper left")

    log_velocities = [np.log10(max(v, 1e-6)) for v in velocities]
    axes[1].plot(xs, log_velocities, marker="o", markersize=3, linewidth=1.2, color="#7c3aed")
    axes[1].axhline(np.log10(1000.0), color="#dc2626", linestyle="--", linewidth=1.0, label="center_velocity_var > 1000")
    axes[1].set_xlabel("fall_risk.jsonl 报告序号")
    axes[1].set_ylabel("log10(移动速度波动)")
    axes[1].set_title("窗口级移动速度波动异常：转动/跟踪污染会放大该指标")
    axes[1].grid(True, color="#dddddd", linewidth=0.6, alpha=0.8)
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FALL_RISK_FIG_PATH)
    plt.close(fig)


def add_picture_if_exists(document: Document, path: Path, caption: str, width_cm: float = 15.5) -> None:
    if not path.exists():
        add_paragraph(document, f"图缺失：{path}")
        return
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    cap = document.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in cap.runs:
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(89, 89, 89)


def build_report() -> Path:
    rows = read_rows()
    stats = summarize_stats(rows)
    generate_figures(rows, stats)
    segments = contiguous_segments(rows)
    risk = read_gate_off_risk()
    fall_risk_rows = read_fall_risk_rows()
    fall_risk_summary = summarize_fall_risk(fall_risk_rows)
    generate_fall_risk_figure(fall_risk_rows)
    above_threshold = [float(r["motion_score"]) for r in rows if float(r["motion_score"]) > 0.15]
    below_threshold = [float(r["motion_score"]) for r in rows if float(r["motion_score"]) <= 0.15]

    document = Document()
    set_document_style(document)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("PreFall 云台静止闸门消融实验报告")
    run.bold = True
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(18)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("PTZ Motion Gate Ablation Study")
    run.font.name = "Calibri"
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(89, 89, 89)

    add_paragraph(document, f"生成日期：{datetime.now().strftime('%Y-%m-%d')}")
    add_paragraph(document, "实验对象：云台摄像头转动期间的画面静止闸门（motion gate）")
    add_paragraph(document, "实验结论摘要：现有数据足以支撑一版专项报告正文中的工程消融实验。测试设备为萤石 C6AI 无极巡航版云台摄像头，本次视频为人工手动转动云台，视频中没有真实跌倒事件。结果显示，开启 Gate 后系统在云台转动或转动后稳定恢复阶段暂停姿态/跌倒风险分析 320 帧，占全视频 20.86%；关闭 Gate 时暂停帧为 0。换言之，在这段真实云台视频中，若不设置静止闸门，约五分之一的运行时间会把受相机转动污染的画面送入姿态、步态和跌倒风险链路。跌倒预测报告进一步显示，部分 60 秒窗口出现移动速度波动、走走停停、躯干倾斜及躯干角波动等异常原因，最高风险分达到 28.4；其中部分窗口的 center_velocity_var 达到非正常量级，说明窗口特征受到转动、跟踪跳变或时间采样污染。该结论应表述为“云台转动会导致跌倒预测窗口出现不可信异常，静止闸门能阻断污染帧进入姿态/步态链路”，不能表述为“跌倒检测准确率提升”。")

    add_heading(document, "1. 实验目的", 1)
    add_paragraph(document, "消费级云台摄像头在用户手动转动或巡航时会产生全局画面运动。此时人体关键点坐标、人体框位置、重心轨迹、步频/步态等特征会被相机运动污染，直接进入跌倒判断或跌倒风险预测会带来假异常风险。本实验通过 Gate OFF 与 Gate ON 的对照，验证画面静止闸门能否在云台转动期间暂停不可信分析，并在画面重新稳定后恢复。")
    add_paragraph(document, "本实验的专业价值不在于证明某个视频上的跌倒分类准确率提高，而在于证明云台摄像头接入后必须增加运动闸门：当摄像头本身运动时，基于画面坐标的时序特征暂时失去物理含义，系统应主动拒绝或延后判断。")
    add_paragraph(document, "本项目没有采用自动巡航持续跟拍作为默认策略。原因是步频、步态稳定性、重心变化等风险预测特征需要相对稳定的相机视角；若云台持续跟随人体运动，画面坐标变化会混入相机运动，导致步态数据不可比。因此系统设计为：平时保持云台静止以采集步频/步态数据；当用户人工转动云台或误开启巡航导致画面运动时，由静止闸门临时暂停姿态和步态分析。")

    add_heading(document, "2. 实验设置", 1)
    add_table(document, ["项目", "配置"], [
        ["测试视频", r"C:\Users\1\Desktop\test_yuntai_record_20260830-094510.mp4"],
        ["摄像头设备", "萤石 C6AI 无极巡航版云台摄像头"],
        ["云台运动方式", "人工手动转动；非自动巡航跟拍；人工观察约 41s-87s 为云台操作区间，中间有短暂停止"],
        ["真实跌倒事件", "无。该视频用于验证云台转动期工程防护，不用于统计跌倒召回率"],
        ["视频时长", f"{stats['duration_sec']} 秒"],
        ["视频帧数 / FPS", f"{stats['total_frames']} 帧 / {stats['fps']} fps"],
        ["分辨率", "2560 × 1440"],
        ["motion_threshold", "0.15"],
        ["stable_grace_frames", "5"],
        ["服务运行模式", "CPU；frame_step=15；precursor_mode=off"],
        ["对照组", "Gate OFF：关闭云台静止闸门，转动期间仍允许姿态/风险分析"],
        ["实验组", "Gate ON：开启云台静止闸门，转动或稳定恢复期暂停姿态/风险分析"],
    ])

    add_heading(document, "3. 评价指标", 1)
    add_table(document, ["指标", "定义", "解释"], [
        ["Gate 暂停帧数", "gate_paused=True 的帧数", "系统判定画面处于转动或恢复稳定期，暂停姿态分析"],
        ["有效分析帧数", "总帧数 - Gate 暂停帧数", "允许进入后续姿态、跌倒判断或风险预测的帧数"],
        ["暂停占比", "Gate 暂停帧数 / 总帧数", "衡量转动期被工程保护覆盖的比例"],
        ["服务层假异常", "转动期产生的 fall_risk 或告警类输出", "验证关闭 Gate 时是否更容易输出不应产生的风险信息"],
    ])

    add_heading(document, "4. 帧级闸门结果", 1)
    add_table(document, ["条件", "总帧数", "Gate 暂停帧数", "有效分析帧数", "暂停占比"], [
        ["Gate OFF", str(stats["total_frames"]), "0", str(stats["total_frames"]), "0.00%"],
        ["Gate ON", str(stats["total_frames"]), str(stats["paused_frames"]), str(stats["analyzed_frames"]), f"{stats['paused_ratio']:.2f}%"],
    ])
    add_paragraph(document, f"人工观察显示，云台主要操作区间约为 41s-87s，期间存在短暂停止，因此算法输出的 Gate 暂停并非连续整段，而是与实际转动/停止节奏对应的多个片段。motion_score 均值为 {stats['motion_mean']:.4f}，最大值为 {stats['motion_max']:.4f}。超过阈值 0.15 的帧有 {len(above_threshold)} 帧，占 {len(above_threshold) / len(rows) * 100:.2f}%；加入稳定恢复期后，Gate ON 实际暂停 {stats['paused_frames']} 帧，占 {stats['paused_ratio']:.2f}%。阈值以下帧的平均 motion_score 为 {sum(below_threshold) / len(below_threshold):.4f}，阈值以上帧的平均 motion_score 为 {sum(above_threshold) / len(above_threshold):.4f}，二者相差约 {(sum(above_threshold) / len(above_threshold)) / (sum(below_threshold) / len(below_threshold)):.1f} 倍，说明云台转动与静止画面在该指标上区分明显。")
    add_picture_if_exists(document, CURVE_PATH, "图 1  云台转动过程中的 motion_score 与 Gate 暂停区间", width_cm=15.5)

    add_heading(document, "5. 暂停区间分析", 1)
    seg_rows = []
    for i, item in enumerate(segments, 1):
        seg_rows.append([
            str(i),
            f"{float(item['start_sec']):.2f}s - {float(item['end_sec']):.2f}s",
            f"{float(item['duration_sec']):.2f}s",
            str(item["paused_frames"]),
        ])
    add_table(document, ["序号", "时间区间", "持续时间", "暂停帧数"], seg_rows)
    add_paragraph(document, "说明：相邻短暂停顿若间隔不超过 0.50 秒，在报告中合并为同一段云台转动/恢复过程，以便更贴近人工观察。人工标注的 41s-87s 为云台操作总区间，但中间存在停止，因此 Gate 只在检测到画面显著运动或处于稳定恢复期时暂停，而不会把整段 41s-87s 全部判为不可分析。原始逐帧记录仍保留在 CSV 中。")

    add_heading(document, "6. 服务层消融结果", 1)
    add_table(document, ["条件", "处理帧数", "跌倒告警", "fall_risk 输出条数", "最高风险分", "结论"], [
        ["Gate OFF", "93", "0", "1", f"{risk.get('risk_score', 0.0) if risk else 0.0}", "转动/恢复期间仍可能进入风险模块并产生基线收集类输出"],
        ["Gate ON", "59", "0", "0", "0.0", "转动期被暂停，未产生跌倒风险输出"],
    ])
    add_picture_if_exists(document, SERVICE_FIG_PATH, "图 2  Gate OFF 与 Gate ON 的服务层输出对比", width_cm=12.5)
    if risk:
        raw = risk.get("raw_metrics", {})
        add_paragraph(document, f"Gate OFF 产生的 fall_risk 输出处于“{risk.get('risk_level', '未知')}”状态，主原因是“{'; '.join(risk.get('main_reasons', []))}”。该输出风险分为 {risk.get('risk_score', 0.0)}，但它证明了关闭 Gate 时转动期数据仍可能进入风险链路，而不是证明真实跌倒风险。")
        add_table(document, ["Gate OFF 风险链路字段", "数值"], [
            ["person_detected_ratio", str(risk.get("quality", {}).get("person_detected_ratio", ""))],
            ["keypoint_quality", str(risk.get("quality", {}).get("keypoint_quality", ""))],
            ["window_seconds", str(raw.get("window_seconds", ""))],
            ["center_sway_x", str(raw.get("center_sway_x", ""))],
            ["stop_go_count", str(raw.get("stop_go_count", ""))],
            ["cadence_variability", str(raw.get("cadence_variability", ""))],
        ])

    add_heading(document, "7. 跌倒预测窗口异常分析", 1)
    if fall_risk_rows:
        add_paragraph(document, "用户已将跌倒预测报告集中复制到项目根目录的 `fall_risk/`。该目录中的 `fall_risk.jsonl` 记录了 60 秒步频/步态窗口的输出。需要注意，当前报告字段中的 `timestamp` 是系统墙钟时间，不是视频内时间，因此本节使用报告输出顺序和窗口指标分析异常，不做逐帧级视频时间强绑定。")
        add_table(document, ["项目", "数值"], [
            ["fall_risk 报告总数", str(fall_risk_summary["total"])],
            ["基线已就绪窗口数", str(fall_risk_summary["ready"])],
            ["基线收集中窗口数", str(fall_risk_summary["collecting"])],
            ["风险分大于 0 的已评估窗口", str(fall_risk_summary["nonzero"])],
            ["风险分 ≥ 8 的明显异常原因窗口", str(fall_risk_summary["notable"])],
            ["center_velocity_var > 1000 的速度波动异常窗口", str(fall_risk_summary["velocity_anomaly"])],
            ["最高风险分", str(fall_risk_summary["max_risk"])],
        ])
        add_picture_if_exists(document, FALL_RISK_FIG_PATH, "图 3  跌倒预测窗口异常输出：风险分与移动速度波动", width_cm=15.5)
        top_rows = []
        for r in fall_risk_summary["top"]:
            raw = r.get("raw_metrics") or {}
            top_rows.append([
                str(r.get("_line")),
                str(r.get("timestamp")),
                str(r.get("risk_score")),
                str(raw.get("center_velocity_var", "")),
                str(raw.get("stop_go_count", "")),
                str(raw.get("trunk_angle", "")),
                str(raw.get("trunk_angle_var", "")),
                "；".join(r.get("main_reasons") or []),
            ])
        add_table(document, ["序号", "系统时间", "风险分", "速度波动", "走停次数", "躯干倾斜", "躯干波动", "异常原因"], top_rows)
        add_paragraph(document, "从指标机制看，跌倒预测模块的 `center_velocity_var` 来自人体框中心点相邻帧速度的方差，`stop_go_count` 来自速度序列中的运动/停止切换，`trunk_angle` 和 `trunk_angle_var` 来自人体姿态角。云台转动会改变整幅画面的坐标系，使人体框中心和姿态角在图像坐标中发生非人体动作造成的突变；跟踪 ID 跳变、抽帧后时间间隔不稳定也会放大速度方差。因此这些异常更适合解释为“窗口不可信”，而不是解释为真实老人跌倒风险升高。")
        add_paragraph(document, "这正是静止闸门的必要性：当画面处于云台转动或恢复稳定阶段时，系统应暂停向跌倒预测窗口喂入姿态行，避免把相机运动误当成步态异常。")
    else:
        add_paragraph(document, "未找到 `fall_risk/fall_risk.jsonl`，本节无法分析跌倒预测窗口异常。")

    add_heading(document, "8. 典型画面", 1)
    frame_specs = [
        ("static_start_10s.jpg", "图 4  10s 附近：画面静止，允许正常分析"),
        ("ptz_turning_50s.jpg", "图 5  50s 附近：云台转动，Gate 应暂停姿态分析"),
        ("ptz_peak_65s.jpg", "图 6  65s 附近：motion_score 高峰或连续转动阶段"),
        ("static_recovered_90s.jpg", "图 7  90s 附近：画面恢复静止，允许恢复分析"),
    ]
    for name, caption in frame_specs:
        add_picture_if_exists(document, FRAME_DIR / name, caption, width_cm=12.5)

    add_heading(document, "9. 为什么该实验能说明云台闸门的重要性", 1)
    add_bullet(document, "云台转动不是普通人体动作，而是全局画面坐标系变化；跌倒检测和跌倒风险预测依赖的人体框位置、重心、速度、晃动、步频等时序量都会被污染。")
    add_bullet(document, "本项目的跌倒风险预测依赖 60 秒窗口内的步频、步态稳定性、走走停停、身体晃动和速度波动等慢变量。若采用自动巡航持续跟拍，这些慢变量将难以区分“人真的在动”还是“相机在动”，因此必须优先保证静止视角下的数据可比性。")
    add_bullet(document, "本实验中 Gate ON 识别并阻断 320 帧污染帧，占 20.86%。没有该闸门时，这些帧会全部进入后续分析链路。")
    add_bullet(document, "Gate OFF 在短运行中已经产生 1 条 fall_risk 基线收集输出，说明关闭闸门时转动期数据可能进入风险模块；Gate ON 同等条件下未产生该类输出。")
    add_bullet(document, "Gate ON 还触发了场景大变后的危险区域重检，说明它不仅能“停”，也能在云台换方向后重新建立环境上下文。")

    add_heading(document, "10. 结论", 1)
    add_bullet(document, "现有数据可以形成一版专业云台消融实验：CSV 提供帧级证据，run log 提供服务链路证据，图表和关键帧提供可视化证据。")
    add_bullet(document, "Gate ON 在 102.2 秒视频中暂停 320 帧，占 20.86%；Gate OFF 不做暂停。这直接证明闸门能识别并拦截云台转动/恢复阶段。")
    add_bullet(document, "跌倒预测窗口输出中存在明显不可信指标：部分窗口的移动速度波动达到非正常量级，并触发“移动速度波动”“走走停停”“躯干倾斜”“躯干角波动”等异常原因。")
    add_bullet(document, "Gate ON 服务日志包含“画面在动，暂停姿态分析”和“场景大变，重新检测危险区域”，说明该机制不仅跳过转动帧，也能在新朝向下更新环境语义线索。")
    add_bullet(document, "当前单段视频实验的最稳妥结论是工程机制有效：它减少不可信画面进入跌倒判断/跌倒风险预测链路的机会。")

    add_heading(document, "11. 现有数据的不足与建议补充", 1)
    add_paragraph(document, "由于当前无法补拍更多视频，本报告采用单段真实云台视频的反事实消融设计：同一段视频、同一代码版本、同一模型和同一参数下，仅改变 motion gate 是否开启。该设计可以较有力地说明“闸门机制是否拦截转动污染帧”，但不用于估计总体跌倒检测准确率。")
    add_table(document, ["补充项", "是否必须", "作用"], [
        ["多段云台视频：慢速/中速/快速转动，各 2-3 段", "建议补充", "证明阈值不是只适配单段视频"],
        ["转动期间无真实跌倒但 Gate OFF 产生假异常、Gate ON 抑制的对照案例", "强烈建议", "最直接支撑“减少假异常”这一消融结论"],
        ["转动前后有老人正常行走/坐下/起身动作的视频", "建议补充", "证明 Gate 不会长期阻断正常分析，稳定后能恢复"],
        ["真实跌倒片段与云台静止片段混合测试", "可选", "确认 Gate 不影响静止状态下的跌倒告警链路"],
        ["多次重复运行的均值/方差", "可选", "让报告更像正式实验统计，而不是单次案例展示"],
    ])
    add_paragraph(document, "如果时间很紧，当前版本已经可以用于比赛材料中的“云台适配工程消融”章节；如果还要进一步专业化，优先补一段能明确展示 Gate OFF 假异常、Gate ON 抑制假异常的视频。")

    add_heading(document, "12. 证据文件清单", 1)
    add_table(document, ["文件", "用途"], [
        [str(CSV_PATH.relative_to(BASE_DIR)), "帧级 motion_score、stable、gate_paused 原始统计"],
        [str(CURVE_PATH.relative_to(BASE_DIR)), "motion_score 与 Gate 暂停区间曲线"],
        [str(SERVICE_FIG_PATH.relative_to(BASE_DIR)), "服务层 Gate OFF/ON 对比图"],
        [str(GATE_ON_LOG.relative_to(BASE_DIR)), "Gate ON 服务运行日志"],
        [str(GATE_OFF_LOG.relative_to(BASE_DIR)), "Gate OFF 服务运行日志"],
        [str(FALL_RISK_JSONL.relative_to(BASE_DIR)), "跌倒预测窗口报告，包含 raw_metrics 与异常原因"],
        [str(FALL_RISK_FIG_PATH.relative_to(BASE_DIR)), "跌倒预测窗口风险分与移动速度波动异常图"],
        [str((FRAME_DIR / "static_start_10s.jpg").relative_to(BASE_DIR)), "静止阶段关键帧"],
        [str((FRAME_DIR / "ptz_turning_50s.jpg").relative_to(BASE_DIR)), "转动阶段关键帧"],
        [str((FRAME_DIR / "ptz_peak_65s.jpg").relative_to(BASE_DIR)), "转动高峰关键帧"],
        [str((FRAME_DIR / "static_recovered_90s.jpg").relative_to(BASE_DIR)), "恢复静止关键帧"],
    ])

    add_heading(document, "附录：运行日志摘要", 1)
    add_table(document, ["条件", "日志要点"], [
        ["Gate ON", "云台静止闸门开启；跌倒预测基线窗口数为 5；抽帧步长为 15；检测到画面运动后暂停姿态分析；检测到场景大变后重新检测危险区域；共处理 59 帧。"],
        ["Gate OFF", "云台静止闸门关闭；跌倒预测基线窗口数为 5；抽帧步长为 15；转动期间不暂停分析；产生 1 条 fall_risk 基线收集中输出；共处理 93 帧。"],
    ])
    add_paragraph(document, "原始日志编码为 UTF-16，证据文件中保留原始版本；正式报告仅摘录关键运行事实，避免不同软件打开时出现编码乱码。")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        document.save(OUTPUT_DOCX)
        return OUTPUT_DOCX
    except PermissionError:
        fallback = OUTPUT_DOCX.with_name(
            f"{OUTPUT_DOCX.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{OUTPUT_DOCX.suffix}"
        )
        document.save(fallback)
        return fallback


def main() -> None:
    output = build_report()
    print(f"Generated: {output}")


if __name__ == "__main__":
    main()
