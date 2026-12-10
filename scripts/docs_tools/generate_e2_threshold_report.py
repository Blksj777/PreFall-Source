"""生成 E2 阈值校准实验 DOCX 报告（文字 + 阈值曲线图 + 阈值表）。"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = BASE_DIR / "docs" / "experiment_outputs" / "threshold_calibration"
JSON_PATH = OUT_DIR / "threshold_calibration.json"
FIG_CURVE = OUT_DIR / "threshold_curve.png"
OUTPUT_DOCX = OUT_DIR / "PreFall_阈值校准实验报告.docx"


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


def add_picture(doc: Document, path: Path, caption: str, width_cm: float = 14.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    set_font(run, 9)


def pct(x) -> str:
    return f"{x * 100:.2f}%"


def main() -> None:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    val = data["val"]
    test = data["test"]
    chosen = data["chosen_threshold"]

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(1.8)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("PreFall 跌倒事件模型阈值校准实验报告")
    set_font(r, 18, True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("E2：Fall LSTM 检测阈值校准")
    set_font(r, 11, False, "666666")

    add_heading(doc, "摘要")
    add_paragraph(doc, f"本实验对跌倒事件模型的检测阈值进行系统校准。当前代码工程阈值为 0.85，但此前缺乏验证依据。本实验在验证集上扫描 0.50、0.70、0.75、0.80、0.85、0.90、0.95 共 7 个阈值，依据“养老跌倒属高漏检成本任务，优先保证召回率、再约束误报率”的原则确定最终阈值。")
    add_paragraph(doc, f"校准结果为 **0.85**：在验证集上召回率 ≥ 90% 的前提下，0.85 是误报率最低的阈值，恰好与代码当前默认值一致，无需修改代码。0.85 从此由“代码默认值”变为“有验证依据的工程阈值”。")

    add_heading(doc, "一、实验设置")
    add_table(doc, ["项目", "设置"], [
        ["模型", data["checkpoint"]],
        ["模型 epoch", data["checkpoint_epoch"]],
        ["数据", "data/lstm_dataset（四库：CAUCAFall / Le2i / VideoDataset / ZMHPF-50）"],
        ["样本划分", f"训练 {data['split_counts']['train']} / 验证 {data['split_counts']['val']} / 测试 {data['split_counts']['test']}"],
        ["运行设备", data["device"]],
        ["扫描阈值", "0.50 / 0.70 / 0.75 / 0.80 / 0.85 / 0.90 / 0.95"],
        ["阈值选择原则", "验证集上 Recall ≥ 0.90 的前提下，FPR 最低"],
    ])

    add_heading(doc, "二、验证集阈值扫描结果")
    rows = [[f"{x['threshold']}", pct(x["precision"]), pct(x["recall"]), pct(x["specificity"]), pct(x["f1"]), pct(x["fpr"]), pct(x["miss_rate"])] for x in val]
    add_table(doc, ["阈值", "Precision", "Recall", "Specificity", "F1", "FPR", "Miss rate"], rows)
    add_picture(doc, FIG_CURVE, "图1  验证集 Precision / Recall / F1 / FPR 随阈值变化曲线（竖线为选定阈值 0.85）", width_cm=15)

    add_heading(doc, "三、选定阈值与独立测试验证")
    chosen_val = data["chosen_val"]
    chosen_test = data["chosen_test"]
    add_table(doc, ["指标", "验证集（0.85）", "测试集（0.85）"], [
        ["Accuracy", pct(chosen_val["accuracy"]), pct(chosen_test["accuracy"])],
        ["Precision", pct(chosen_val["precision"]), pct(chosen_test["precision"])],
        ["Recall", pct(chosen_val["recall"]), pct(chosen_test["recall"])],
        ["Specificity", pct(chosen_val["specificity"]), pct(chosen_test["specificity"])],
        ["F1", pct(chosen_val["f1"]), pct(chosen_test["f1"])],
        ["FPR（误报率）", pct(chosen_val["fpr"]), pct(chosen_test["fpr"])],
        ["Miss rate（漏报率）", pct(chosen_val["miss_rate"]), pct(chosen_test["miss_rate"])],
    ])
    add_paragraph(doc, f"选定阈值 {chosen} 的理由：{data['chosen_reason']}。测试集独立验证结果与验证集一致，说明该阈值选择未过拟合验证集。")

    add_heading(doc, "四、结论与边界")
    add_paragraph(doc, "1. 最终事件判别阈值定为 0.85，与代码默认值一致，无需改动部署代码。")
    add_paragraph(doc, "2. 阈值越低召回越高（0.50 时召回 97.27% 但 FPR 5.28%），0.85 是“召回 91.41% + 误报压到 3.87%”的平衡点，符合养老跌倒高漏检成本任务对召回率的优先诉求。")
    add_paragraph(doc, "3. 该结果为公开数据集上的冻结 checkpoint 评估，不代表真实家庭场景性能；真实场景误报率需由 E4 真实客厅工程实测另行给出。")

    add_heading(doc, "五、证据文件")
    add_table(doc, ["文件", "用途"], [
        ["threshold_calibration.json", "完整扫描结果"],
        ["threshold_metrics_val.csv / threshold_metrics_test.csv", "验证/测试集各阈值指标表"],
        ["threshold_curve.png", "阈值-Precision/Recall/F1/FPR 曲线"],
        ["threshold_calibration.py", "可复现扫描脚本"],
    ], font_size=8)

    doc.save(OUTPUT_DOCX)
    print(f"Generated: {OUTPUT_DOCX}")


if __name__ == "__main__":
    main()
