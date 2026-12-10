# -*- coding: utf-8 -*-
"""报告统一落盘：各模块回调结果写入 data/reports/ 下的 JSONL，供报告前端读取。

每个报告类型一个 .jsonl 文件（每行一个 JSON，追加写），前端 report_server.py 直接扫描展示。

报告类型 kind:
    alert       跌倒告警事件（含截图/片段路径、置信度、人 ID）
    alert_video 告警回看视频生成状态
    fall_risk   跌倒风险预测（步频/步态为主，DRI 八维为辅）
    environment 环境报告（画面质量 + 居家风险）
    behavior    行为日报告（活跃/静止/躺卧/步频等）
    dri         每日风险指数（等级/分数/趋势）
    mental      心理风险评分（异常概率/是否用音频）
    timeline    App 时间轴事件（检测服务与业务后端可聚合使用）

用法：
    from report_store import ReportStore
    store = ReportStore("data/reports")
    store.record("alert", {...})
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ReportStore:
    """报告落盘器：按类型追加写 JSONL。"""

    def __init__(self, data_dir: str | Path = "data/reports") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def path(self, kind: str) -> Path:
        return self.data_dir / f"{kind}.jsonl"

    def record(self, kind: str, report: dict[str, Any]) -> None:
        """追加一条报告。report 需为可 JSON 序列化的 dict。"""
        try:
            with self.path(kind).open("a", encoding="utf-8") as f:
                f.write(json.dumps(report, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:  # noqa: BLE001
            print(f"[REPORT] 落盘失败({kind}): {exc}")

    def read(self, kind: str, limit: int = 200) -> list[dict[str, Any]]:
        """读取某类型最近 limit 条报告（倒序，最新在前）。"""
        p = self.path(kind)
        if not p.exists():
            return []
        try:
            lines = p.read_text(encoding="utf-8").strip().splitlines()
        except Exception:  # noqa: BLE001
            return []
        items = []
        for line in reversed(lines[-limit:]):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except Exception:  # noqa: BLE001
                continue
        return items
