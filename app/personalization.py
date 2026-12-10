"""个性化数据自动收集与基线校准。

目标：让系统「插电即用、后台悄悄变准」。运行过程中自动收集老人的正常活动
前兆信号，攒够后自动算个人基线，并用基线校准前兆检测阈值（代替全局阈值）。

三个组成部分：
    - SampleCollector：运行中自动收集「低风险帧」的前兆信号到本地 CSV
    - compute_baseline：从样本 CSV 算每个信号的 mean / std
    - calibrate_config：用个人基线校准 PrecursorConfig 的阈值（mean + k*std）
"""

from __future__ import annotations

import copy
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from fall_precursor import PrecursorConfig

# 收集哪些前兆信号（对应 PrecursorResult.signals 的键）
SIGNAL_COLUMNS = ["body_angle", "tilt_rate", "drop_accel", "jitter", "cadence", "hand_support"]


@dataclass
class PersonalizationConfig:
    """个性化自动收集配置。"""

    sample_dir: str | Path  # 样本和基线存放目录
    target_samples: int = 5000  # 攒够多少个正常样本自动算基线
    low_risk_threshold: float = 30.0  # 风险分低于此值才算正常帧，才收集
    std_multiplier: float = 3.0  # 基线阈值 = mean + k * std


class SampleCollector:
    """正常帧前兆信号的自动收集器。

    只收集「低风险」帧的信号（排除异常/前兆帧），避免把异常样本混进个人基线。
    """

    def __init__(self, config: PersonalizationConfig) -> None:
        self.config = config
        self.sample_dir = Path(config.sample_dir)
        self.sample_dir.mkdir(parents=True, exist_ok=True)
        self.samples_path = self.sample_dir / "samples.csv"
        self.baseline_path = self.sample_dir / "baseline.json"
        self._count = self._count_existing()

    def _count_existing(self) -> int:
        if not self.samples_path.exists():
            return 0
        try:
            with self.samples_path.open("r", encoding="utf-8") as file:
                return max(0, sum(1 for _ in file) - 1)  # 减表头
        except (OSError, UnicodeDecodeError):
            return 0

    @property
    def sample_count(self) -> int:
        return self._count

    def baseline_exists(self) -> bool:
        return self.baseline_path.exists()

    def collect(self, signals: dict[str, Any], risk_score: float, timestamp_sec: float) -> bool:
        """收集一帧正常信号，返回是否攒够目标样本数。"""
        if not signals:
            return False
        if risk_score >= self.config.low_risk_threshold:
            return False
        write_header = not self.samples_path.exists()
        with self.samples_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if write_header:
                writer.writerow(["timestamp_sec"] + SIGNAL_COLUMNS)
            row = [f"{timestamp_sec:.3f}"] + [f"{signals.get(col, 0.0):.6f}" for col in SIGNAL_COLUMNS]
            writer.writerow(row)
        self._count += 1
        return self._count >= self.config.target_samples

    def archive_and_reset(self) -> None:
        """把当前样本归档并清零，重新开始收集。

        用于首次基线算完后继续积累新样本，实现「持续更新、越用越准」。
        """
        if self.samples_path.exists():
            stamp = time.strftime("%Y%m%d-%H%M%S")
            archived = self.sample_dir / f"samples_{stamp}.csv"
            self.samples_path.rename(archived)
        self._count = 0


def compute_baseline(samples_path: str | Path) -> dict[str, dict[str, float]]:
    """从样本 CSV 计算每个信号的 mean / std。"""
    df = pd.read_csv(samples_path)
    baseline: dict[str, dict[str, float]] = {}
    for col in SIGNAL_COLUMNS:
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(values) < 10:
            continue
        baseline[col] = {"mean": round(float(values.mean()), 6), "std": round(float(values.std()), 6)}
    return baseline


def calibrate_config(
    baseline: dict[str, dict[str, float]],
    config: PrecursorConfig,
    std_multiplier: float,
) -> PrecursorConfig:
    """用个人基线校准 PrecursorConfig 的阈值（阈值 = mean + k * std）。

    基线里没有的信号保持原阈值。带下限保护，避免 std 接近 0 时阈值过低导致
    疯狂误报。
    """
    cfg = copy.copy(config)
    if "tilt_rate" in baseline:
        cfg.tilt_rate_threshold = max(
            10.0, baseline["tilt_rate"]["mean"] + std_multiplier * baseline["tilt_rate"]["std"]
        )
    if "jitter" in baseline:
        cfg.jitter_threshold = max(0.02, baseline["jitter"]["mean"] + std_multiplier * baseline["jitter"]["std"])
    if "body_angle" in baseline:
        cfg.tilt_angle_threshold = max(
            20.0, baseline["body_angle"]["mean"] + std_multiplier * baseline["body_angle"]["std"]
        )
    if "drop_accel" in baseline:
        cfg.drop_accel_threshold = max(
            0.02, baseline["drop_accel"]["mean"] + std_multiplier * baseline["drop_accel"]["std"]
        )
    return cfg
