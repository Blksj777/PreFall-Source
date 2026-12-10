"""前兆模型微调数据自动收集。

运行中自动收集「低风险 3 秒 pose 窗口」(该老人的正常活动)存为 npy,
攒够目标数量后提示可以触发微调。这些样本作为个性化微调的负样本
(正常活动),与通用模型的正样本(摔倒前 3 秒)一起微调,让模型学会
「这个老人的正常动作模式」,从而降低真实场景误报。

样本格式与训练数据一致:(TIME_STEPS=60, 54) float32。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np


class PrecursorSampleCollector:
    """低风险正常窗口的自动收集器。"""

    def __init__(self, sample_dir: str | Path, target_samples: int = 500) -> None:
        self.sample_dir = Path(sample_dir)
        self.sample_dir.mkdir(parents=True, exist_ok=True)
        self.target_samples = target_samples
        self._count = len(list(self.sample_dir.glob("sample_*.npy")))

    @property
    def count(self) -> int:
        return self._count

    def collect(self, sample: np.ndarray, timestamp_sec: float) -> bool:
        """保存一个窗口,返回是否攒够目标数。"""
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = self.sample_dir / f"sample_{stamp}_{int(timestamp_sec * 1000)}.npy"
        np.save(path, np.asarray(sample, dtype=np.float32))
        self._count += 1
        return self._count >= self.target_samples

    def archive_and_reset(self) -> None:
        """把已收集样本归档到子目录并清零(用于触发微调后重新积累)。"""
        archive_dir = self.sample_dir / "archived"
        archive_dir.mkdir(parents=True, exist_ok=True)
        for path in self.sample_dir.glob("sample_*.npy"):
            target = archive_dir / path.name
            if not target.exists():
                path.rename(target)
        self._count = 0
