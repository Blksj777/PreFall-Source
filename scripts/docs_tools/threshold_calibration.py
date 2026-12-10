"""E2 阈值校准：在验证集上扫描跌倒概率阈值，输出 Precision/Recall/F1/FPR 表并确定最终阈值。

按实验方案：阈值扫描只在验证集(val)上做，测试集(test)只用于最终阈值验证，
不参与阈值选择。当前工程阈值 0.85 尚无验证依据，本脚本把它变成有验证依据的工程阈值。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1]  # scripts/
COMMON_DIR = SCRIPT_DIR / "common"
TRAIN_DIR = SCRIPT_DIR / "training"
APP_DIR = SCRIPT_DIR.parent / "app"
for p in [str(SCRIPT_DIR), str(COMMON_DIR), str(TRAIN_DIR), str(APP_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from fall_lstm_model import FallLSTM  # noqa: E402
from fall_dataset_utils import PROJECT_DIR, resolve_project_path  # noqa: E402
from train_fall_lstm import choose_device, load_dataset, scale_with_stats, split_indices  # noqa: E402

DEFAULT_DATASET = PROJECT_DIR / "data" / "lstm_dataset"
DEFAULT_CKPT = PROJECT_DIR / "models" / "fall_lstm" / "fall_lstm_best.pt"
OUT_DIR = PROJECT_DIR / "docs" / "experiment_outputs" / "threshold_calibration"

THRESHOLDS = [0.50, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def compute_metrics(probs: np.ndarray, y_true: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    labels = y_true.astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    total = max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    return {
        "threshold": threshold,
        "accuracy": round((tp + tn) / total, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1": round(f1, 4),
        "fpr": round(fp / max(fp + tn, 1), 4),
        "miss_rate": round(fn / max(fn + tp, 1), 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


@torch.no_grad()
def predict_probs(model: torch.nn.Module, x_scaled: np.ndarray, indices: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    batch_size = 256
    probs_list: list[np.ndarray] = []
    for i in range(0, len(indices), batch_size):
        idx = indices[i : i + batch_size]
        xb = torch.from_numpy(x_scaled[idx]).to(device)
        logits = model(xb)
        probs_list.append(torch.sigmoid(logits).cpu().numpy().ravel())
    return np.concatenate(probs_list)


def scan_thresholds(probs: np.ndarray, y: np.ndarray, indices: np.ndarray) -> list[dict]:
    y_sub = y[indices].astype(int)
    return [compute_metrics(probs, y_sub, t) for t in THRESHOLDS]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-dir", default=str(DEFAULT_DATASET))
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    ap.add_argument("--output-dir", default=str(OUT_DIR))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    dataset_dir = resolve_project_path(args.dataset_dir)
    checkpoint_path = resolve_project_path(args.checkpoint)
    output_dir = resolve_project_path(args.output_dir)
    device = choose_device(args.device)

    x, y, metadata = load_dataset(dataset_dir)
    splits = split_indices(metadata)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    summary = checkpoint.get("summary", {})
    model_config = summary.get("model", {})
    feature_mean = checkpoint.get("feature_mean")
    feature_std = checkpoint.get("feature_std")
    if feature_mean is None or feature_std is None:
        ckpt_dir = checkpoint_path.parent
        feature_mean = np.load(ckpt_dir / "feature_mean.npy")
        feature_std = np.load(ckpt_dir / "feature_std.npy")
    x_scaled = scale_with_stats(x, np.asarray(feature_mean), np.asarray(feature_std))

    model = FallLSTM(
        input_size=int(model_config.get("input_size", x.shape[-1])),
        hidden_size=int(model_config.get("hidden_size", 96)),
        num_layers=int(model_config.get("num_layers", 2)),
        dropout=float(model_config.get("dropout", 0.25)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    val_probs = predict_probs(model, x_scaled, splits["val"], device)
    test_probs = predict_probs(model, x_scaled, splits["test"], device)

    val_rows = scan_thresholds(val_probs, y, splits["val"])
    test_rows = scan_thresholds(test_probs, y, splits["test"])

    # 选定最终阈值：优先保证 Recall（养老高漏检成本），在 Recall>=0.90 前提下选 FPR 最低；否则选 F1 最高
    high_recall = [r for r in val_rows if r["recall"] >= 0.90]
    chosen = min(high_recall, key=lambda r: r["fpr"]) if high_recall else max(val_rows, key=lambda r: r["f1"])
    chosen_test = next(r for r in test_rows if abs(r["threshold"] - chosen["threshold"]) < 1e-9)

    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "device": str(device),
        "split_counts": {s: int(len(idx)) for s, idx in splits.items()},
        "val": val_rows,
        "test": test_rows,
        "chosen_threshold": chosen["threshold"],
        "chosen_reason": "验证集 Recall>=0.90 时 FPR 最低" if high_recall else "验证集 F1 最高",
        "chosen_val": chosen,
        "chosen_test": chosen_test,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "threshold_calibration.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # CSV 表
    import csv

    for split, rows, name in [("val", val_rows, "val"), ("test", test_rows, "test")]:
        with (output_dir / f"threshold_metrics_{name}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["threshold", "accuracy", "precision", "recall", "specificity", "f1", "fpr", "miss_rate", "tp", "tn", "fp", "fn"])
            for r in rows:
                w.writerow([r["threshold"], r["accuracy"], r["precision"], r["recall"], r["specificity"], r["f1"], r["fpr"], r["miss_rate"], r["tp"], r["tn"], r["fp"], r["fn"]])

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\n最终选定阈值: {chosen['threshold']}")
    print(f"  val:  Precision={chosen['precision']}  Recall={chosen['recall']}  F1={chosen['f1']}  FPR={chosen['fpr']}")
    print(f"  test: Precision={chosen_test['precision']}  Recall={chosen_test['recall']}  F1={chosen_test['f1']}  FPR={chosen_test['fpr']}")
    print(f"输出目录: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
