from __future__ import annotations

import csv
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
OUT_DIR = BASE_DIR / "docs" / "experiment_outputs" / "mental_health_aux"
FIG_DIR = OUT_DIR / "figures"
OUTPUT_DOCX = OUT_DIR / "PreFall_心理状态辅助评估模型验证报告.docx"
METRICS_CSV = OUT_DIR / "mental_model_metrics.csv"
SUMMARY_MD = OUT_DIR / "mental_model_summary.md"

VISUAL_LOG = Path(r"C:\Users\1\Desktop\phys\MPDD-main(3)\MPDD-main\logs\csv_seg_1s_2labels_ml25_s8888\result_2026-08-21-01.57.26.log")
BASELINE_LOG = Path(r"C:\Users\1\Desktop\phys\MPDD-main(3)\MPDD-main\logs\csv_seg_1s_2labels\result_2026-08-21-01.44.22.log")
OVERSAMPLE_LOG = Path(r"C:\Users\1\Desktop\phys\MPDD-main(3)\MPDD-main\logs\csv_seg_1s_2labels_os_s8888\result_2026-08-21-02.09.20.log")

VISUAL_MODEL = BASE_DIR / "models" / "mental_risk_visual_best.pth"
DUAL_MODEL = BASE_DIR / "models" / "mental_risk_best.pth"


def set_font(run, size: float, bold: bool = False, color: str | None = None) -> None:
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def set_cell_shading(cell, fill: str) -> None:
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


def add_table(doc: Document, headers: list[str], rows: list[list[Any]], font_size: float = 9.5) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        set_cell_shading(cell, "D9EAF7")
        run = cell.paragraphs[0].add_run(str(h))
        set_font(run, font_size, True)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            run = cells[i].paragraphs[0].add_run(str(value))
            set_font(run, font_size)
    doc.add_paragraph()


def add_picture(doc: Document, path: Path, caption: str, width_cm: float = 13.5) -> None:
    if not path.exists():
        add_paragraph(doc, f"{caption}（图片未生成：{path.name}）")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    set_font(run, 9)


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def metrics_from_cm(cm: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / cm.sum()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "fpr": fpr,
        "fnr": fnr,
        "f1": f1,
    }


def setup_font() -> None:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def make_figures() -> None:
    setup_font()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cm = np.array([[25, 1], [6, 2]])
    fig, ax = plt.subplots(figsize=(5.2, 4.5), dpi=180)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["预测正常", "预测异常风险"])
    ax.set_yticks([0, 1], ["真实正常", "真实异常风险"])
    ax.set_title("纯视觉模型验证集混淆矩阵")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="#111827", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mental_visual_confusion_matrix.png")
    plt.close(fig)

    labels = ["初版视觉\nml30", "优化视觉\nml25/s8888", "过采样高召回\nos/s8888", "双模态归档\nA+V"]
    weighted_f1 = [70.99, 75.64, 64.42, 78.19]
    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=180)
    bars = ax.bar(labels, weighted_f1, color=["#64748b", "#2563eb", "#f97316", "#16a34a"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Weighted F1（%）")
    ax.set_title("心理辅助评估模型配置对比")
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    for bar, value in zip(bars, weighted_f1):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.2f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mental_model_comparison.png")
    plt.close(fig)

    labels = ["0.50\n单模型", "0.40\n集成推荐", "0.35\n高召回"]
    recalls = [0, 57, 85.7]
    false_positives = [0, 11, 15]
    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(7.2, 4.0), dpi=180)
    ax1.bar(x - 0.18, recalls, width=0.36, color="#2563eb", label="异常召回率")
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("异常召回率（%）")
    ax1.set_xticks(x, labels)
    ax1.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax2 = ax1.twinx()
    ax2.bar(x + 0.18, false_positives, width=0.36, color="#f97316", label="误报数")
    ax2.set_ylim(0, 18)
    ax2.set_ylabel("误报数（30段验证样本）")
    ax1.set_title("心理筛查阈值权衡（归档验证集）")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mental_threshold_tradeoff.png")
    plt.close(fig)


def write_outputs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_figures()

    cm_visual = np.array([[25, 1], [6, 2]])
    visual = metrics_from_cm(cm_visual)
    cm_baseline = np.array([[21, 7], [4, 4]])
    baseline = metrics_from_cm(cm_baseline)
    cm_os = np.array([[14, 12], [1, 7]])
    oversample = metrics_from_cm(cm_os)

    rows = [
        ["纯视觉优化模型 ml25/s8888", "34", "75.64%", pct(visual["accuracy"]), pct(visual["precision"]), pct(visual["recall"]), pct(visual["specificity"]), pct(visual["f1"]), "[[25,1],[6,2]]"],
        ["纯视觉初版 ml30", "36", "70.99%", pct(baseline["accuracy"]), pct(baseline["precision"]), pct(baseline["recall"]), pct(baseline["specificity"]), pct(baseline["f1"]), "[[21,7],[4,4]]"],
        ["纯视觉过采样高召回版", "34", "64.42%", pct(oversample["accuracy"]), pct(oversample["precision"]), pct(oversample["recall"]), pct(oversample["specificity"]), pct(oversample["f1"]), "[[14,12],[1,7]]"],
        ["音频+视觉双模态模型", "归档训练验证", "78.19%", "未在当前日志中定位完整混淆矩阵", "-", "-", "-", "-", "正式权重 models/mental_risk_best.pth"],
    ]
    with METRICS_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["模型/配置", "验证样本数", "Weighted F1", "Accuracy", "异常Precision", "异常Recall", "Specificity", "异常F1", "证据"])
        writer.writerows(rows)

    SUMMARY_MD.write_text(
        f"""# 心理状态辅助评估模型验证摘要

评估时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

本报告用于心理状态风险辅助评估模块，不作为医学诊断。当前可追溯完整指标来自纯视觉 OpenFace 709维模型：验证集34段，混淆矩阵 [[25,1],[6,2]]，Weighted F1 为 75.64%，异常风险类召回率为 25.00%。音频MFCC 64维 + OpenFace 709维双模态模型归档最佳 Weighted F1 为 78.19%，已作为正式权重 `{DUAL_MODEL}`，但当前目录未定位到完整逐项混淆矩阵日志，因此报告中只作为模型配置对比结论，不补写 Precision/Recall。

核心结论：心理模块可作为用户状态辅助提示和 DRI 弱信号来源，但不能作为跌倒风险主判断依据，也不能表述为心理疾病诊断。
""",
        encoding="utf-8",
    )

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(1.8)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("心理状态辅助评估模型验证报告")
    set_font(run, 18, True)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run(f"评估时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    set_font(run, 10, False, "666666")

    add_heading(doc, "一、模型与数据概况")
    add_table(doc, ["项目", "内容"], [
        ["模块定位", "心理状态风险辅助评估；不作为医学诊断，不作为跌倒风险主判断依据"],
        ["模型来源", "MPDD 方向改造的时序分类模型"],
        ["正式部署权重", str(DUAL_MODEL)],
        ["视觉回退权重", str(VISUAL_MODEL)],
        ["正式双模态输入", "音频 MFCCs 64维 + 面部 OpenFace 709维"],
        ["纯视觉验证输入", "面部 OpenFace 709维"],
        ["任务标签", "正常状态 / 异常风险状态"],
        ["训练数据规模", "337段 / 89人；bin_category 分布：正常258段 / 异常79段"],
        ["划分策略", "按 person_id 分组划分，避免同一人同时出现在训练与验证中"],
        ["主要验证日志", str(VISUAL_LOG)],
    ])

    add_heading(doc, "二、验证集核心指标")
    add_table(doc, ["指标", "纯视觉优化模型（可追溯完整验证）"], [
        ["Weighted F1", "75.64%"],
        ["异常风险类 F1", pct(visual["f1"])],
        ["异常风险类 Precision", pct(visual["precision"])],
        ["异常风险类 Recall", pct(visual["recall"])],
        ["Specificity", pct(visual["specificity"])],
        ["Accuracy", pct(visual["accuracy"])],
        ["FPR", pct(visual["fpr"])],
        ["FNR", pct(visual["fnr"])],
        ["混淆矩阵", "[[25, 1], [6, 2]]"],
    ])
    add_paragraph(doc, "说明：本节使用纯视觉优化模型的日志作为完整可追溯指标来源。正式双模态模型归档 Best Weighted F1 为 78.19%，但当前目录未定位到完整混淆矩阵日志，因此不补写其 Precision、Recall 或 Accuracy。")

    add_heading(doc, "三、可视化")
    add_picture(doc, FIG_DIR / "mental_visual_confusion_matrix.png", "图1  纯视觉模型验证集混淆矩阵", width_cm=11)
    add_picture(doc, FIG_DIR / "mental_model_comparison.png", "图2  心理辅助评估模型配置对比", width_cm=13.5)
    add_picture(doc, FIG_DIR / "mental_threshold_tradeoff.png", "图3  阈值选择下异常召回与误报数权衡", width_cm=13.5)

    add_heading(doc, "四、完整指标对照表")
    add_table(doc, ["模型/配置", "验证样本", "Weighted F1", "Accuracy", "异常Precision", "异常Recall", "Specificity", "异常F1"], [
        ["纯视觉初版 ml30", "36", "70.99%", pct(baseline["accuracy"]), pct(baseline["precision"]), pct(baseline["recall"]), pct(baseline["specificity"]), pct(baseline["f1"])],
        ["纯视觉优化 ml25/s8888", "34", "75.64%", pct(visual["accuracy"]), pct(visual["precision"]), pct(visual["recall"]), pct(visual["specificity"]), pct(visual["f1"])],
        ["过采样高召回版", "34", "64.42%", pct(oversample["accuracy"]), pct(oversample["precision"]), pct(oversample["recall"]), pct(oversample["specificity"]), pct(oversample["f1"])],
        ["音频+视觉双模态", "归档训练验证", "78.19%", "未定位完整日志", "-", "-", "-", "-"],
    ])

    add_heading(doc, "五、指标说明")
    add_paragraph(doc, "Weighted F1：按类别样本数加权后的F1，适合类别不均衡数据的总体评估；但它可能掩盖少数异常类召回不足的问题。")
    add_paragraph(doc, "异常风险类 Precision = TP / (TP + FP)：系统提示异常风险时，实际为异常风险样本的比例。")
    add_paragraph(doc, "异常风险类 Recall = TP / (TP + FN)：真实异常风险样本中被模型检出的比例。心理辅助筛查场景更关注召回，但过高误报会降低用户信任。")
    add_paragraph(doc, "Specificity = TN / (TN + FP)：正常样本被正确排除的比例。FPR = 1 - Specificity，表示正常状态被误提示为异常风险的比例。")
    add_paragraph(doc, "FNR = 1 - Recall，表示异常风险样本被漏掉的比例。")

    add_heading(doc, "六、结论")
    add_paragraph(doc, "当前心理状态辅助评估模块已经具备完整推理链路：OpenFace面部行为特征可输入视觉模型；本地媒体文件可进一步提取音频MFCCs，与OpenFace组成双模态输入。双模态模型归档 Best Weighted F1 为 78.19%，优于纯视觉优化模型的 75.64%。")
    add_paragraph(doc, "但从可追溯的纯视觉验证集混淆矩阵看，异常风险类召回率只有25.00%，说明该模块对少数异常状态仍存在明显漏检风险。过采样版本可将异常召回提高到87.50%，但会带来较多正常样本误报，Weighted F1 下降到64.42%。")
    add_paragraph(doc, "因此，报告建议将心理模块定位为“心理状态风险辅助提示”或“DRI辅助维度”，用于提醒家属关注长期状态变化，而不是作为心理疾病诊断、医学筛查结论或跌倒风险主判断依据。后续若要提升可信度，需要补充真实家庭场景下的音视频样本，并保留独立测试集重新评估。")

    add_heading(doc, "七、证据文件")
    add_table(doc, ["文件", "用途"], [
        [str(VISUAL_LOG), "纯视觉优化模型完整训练/验证日志"],
        [str(BASELINE_LOG), "纯视觉初版对照日志"],
        [str(OVERSAMPLE_LOG), "过采样高召回对照日志"],
        [str(METRICS_CSV), "本报告指标汇总表"],
        [str(SUMMARY_MD), "本报告摘要"],
        [str(DUAL_MODEL), "正式双模态心理风险模型权重"],
        [str(VISUAL_MODEL), "纯视觉回退模型权重"],
    ], font_size=8)

    try:
        doc.save(OUTPUT_DOCX)
        saved = OUTPUT_DOCX
    except PermissionError:
        saved = OUTPUT_DOCX.with_name(f"{OUTPUT_DOCX.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{OUTPUT_DOCX.suffix}")
        doc.save(saved)
    print(f"Generated: {saved}")
    print(f"Generated: {METRICS_CSV}")
    print(f"Generated: {SUMMARY_MD}")


if __name__ == "__main__":
    write_outputs()
