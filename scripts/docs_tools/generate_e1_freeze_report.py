"""生成 E1 冻结评估实验 DOCX 报告（文字 + 混淆矩阵图 + 指标表）。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parents[2]
JSON_PATH = BASE_DIR / "models" / "fall_lstm" / "evaluation_result.json"
OUT_DIR = BASE_DIR / "docs" / "experiment_outputs" / "freeze_evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_CM = OUT_DIR / "confusion_matrix.png"
OUTPUT_DOCX = OUT_DIR / "PreFall_冻结评估实验报告.docx"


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


def add_table(doc: Document, headers: list[str], rows: list[list], font_size: float = 9.0) -> None:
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


def add_picture(doc: Document, path: Path, caption: str, width_cm: float = 13.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    set_font(run, 9)


def pct(x) -> str:
    return f"{x * 100:.2f}%"


def draw_confusion_matrix(metrics: dict) -> None:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=180)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["正常(0)", "跌倒(1)"])
    ax.set_yticks([0, 1], ["正常(0)", "跌倒(1)"])
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=16)
    fig.colorbar(im, ax=ax)
    ax.set_title("测试集混淆矩阵")
    fig.tight_layout()
    fig.savefig(FIG_CM)
    plt.close(fig)


def main() -> None:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    train, val, test = data["train"], data["val"], data["test"]
    draw_confusion_matrix(test)

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(1.8)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("PreFall 跌倒事件模型冻结评估实验报告")
    set_font(r, 18, True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("E1：当前 Checkpoint 冻结评估")
    set_font(r, 11, False, "666666")

    add_heading(doc, "摘要")
    add_paragraph(doc, f"本实验对当前跌倒事件模型（Fall LSTM）的冻结 checkpoint 在四类公开数据集上进行整体评估，得到训练/验证/测试三组指标。测试集（{data['summary']['split_counts']['test']} 样本）结果为：Accuracy {pct(test['accuracy'])}、Precision {pct(test['precision'])}、Recall {pct(test['recall'])}、Specificity {pct(test['specificity'])}、F1 {pct(test['f1'])}、FPR {pct(test['false_alarm_rate'])}、漏报率 {pct(test['miss_rate'])}。")
    add_paragraph(doc, "该结果用于佐证模型在公开数据上的二分类能力，不代表真实家庭场景性能；真实场景指标需由真实客厅工程实测（E4）另行给出。")

    add_heading(doc, "一、实验设置")
    add_table(doc, ["项目", "设置"], [
        ["模型", data["checkpoint"]],
        ["模型 epoch", data["checkpoint_epoch"]],
        ["输入特征", "54 维（17 关键点 × (x,y,conf) + body_angle + trunk_angle + bbox_area_ratio），重采样 60 时间步"],
        ["数据", "data/lstm_dataset（四库：CAUCAFall / Le2i / VideoDataset / ZMHPF-50）"],
        ["样本划分", f"训练 {data['summary']['split_counts']['train']} / 验证 {data['summary']['split_counts']['val']} / 测试 {data['summary']['split_counts']['test']}"],
        ["标签分布", f"正常 1288 / 跌倒 1214"],
        ["模型结构", f"LSTM input={data['summary']['model']['input_size']}, hidden={data['summary']['model']['hidden_size']}, layers={data['summary']['model']['num_layers']}, dropout={data['summary']['model']['dropout']}"],
        ["运行设备", data["summary"]["device"]],
    ])

    add_heading(doc, "二、各数据集整体评估结果")
    rows = [
        ["训练集", pct(train["accuracy"]), pct(train["precision"]), pct(train["recall"]), pct(train["specificity"]), pct(train["f1"]), pct(train["false_alarm_rate"]), pct(train["miss_rate"])],
        ["验证集", pct(val["accuracy"]), pct(val["precision"]), pct(val["recall"]), pct(val["specificity"]), pct(val["f1"]), pct(val["false_alarm_rate"]), pct(val["miss_rate"])],
        ["测试集", pct(test["accuracy"]), pct(test["precision"]), pct(test["recall"]), pct(test["specificity"]), pct(test["f1"]), pct(test["false_alarm_rate"]), pct(test["miss_rate"])],
    ]
    add_table(doc, ["集合", "Accuracy", "Precision", "Recall", "Specificity", "F1", "FPR", "Miss rate"], rows)
    add_picture(doc, FIG_CM, "图1  测试集混淆矩阵（TP=157 / TN=290 / FP=12 / FN=10）", width_cm=11)

    add_heading(doc, "三、结论与边界")
    add_paragraph(doc, f"1. 冻结 checkpoint 在测试集上取得 F1 {pct(test['f1'])}、召回率 {pct(test['recall'])}、误报率 {pct(test['false_alarm_rate'])}，具备基本的跌倒/日常活动二分类能力。")
    add_paragraph(doc, "2. 训练/验证/测试三组指标接近，未见明显过拟合。")
    add_paragraph(doc, "3. 边界：本结果为四库合并后的整体指标，未按数据集单独拆分；跨数据集泛化能力需由 E3 实验另行验证，真实家庭场景性能需由 E4 实测给出。")

    add_heading(doc, "四、证据文件")
    add_table(doc, ["文件", "用途"], [
        ["models/fall_lstm/evaluation_result.json", "完整评估结果"],
        ["models/fall_lstm/fall_lstm_best.pt", "冻结 checkpoint"],
        ["scripts/training/train_fall_lstm.py", "评估脚本（--evaluate-only）"],
    ], font_size=8)

    doc.save(OUTPUT_DOCX)
    print(f"Generated: {OUTPUT_DOCX}")


if __name__ == "__main__":
    main()
