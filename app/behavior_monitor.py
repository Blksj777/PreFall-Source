"""客厅行为监测：从日常视频流中提取行为信号，输出日报告与风险评分。

思路借鉴 CarePredict 的「行为组学」：先用一段时间建立老人自己的行为基线，
当行为显著偏离基线（如活动量骤减、长时间静止、长时间无人）时给出风险提示，
实现「提前数小时~数天」的健康风险预警（区别于秒级跌倒前兆）。

行为信号（每 5 分钟聚合一次）：
    - 活跃时长 / 静止时长 / 无人时长
    - 平均步频（复用前兆模块 cadence）
    - 位置分布（3x3 网格，或配置的语义区域停留）

输出：
    - 5 分钟摘要写入 data/behavior/daily/YYYY-MM-DD.csv
    - 每日报告（on_report 回调）：当天行为摘要 + 偏离基线的异常提示 + 风险评分(0-100)

典型用法（由 FallAlertService 集成，每帧喂入轻量信息）：
    monitor = BehaviorMonitor(config)
    monitor.update({"person_detected": True, "center_x": 0.5, "center_y": 0.6,
                    "cadence": 1.2, "is_active": True}, timestamp_sec)
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

# 活跃判定：bbox 中心移动距离超过该值（归一化坐标）视为「在动」
ACTIVE_MOVE_THRESHOLD = 0.008
# 网格划分：无语义区域时用 3x3 统计位置分布
GRID_N = 3


@dataclass
class BehaviorConfig:
    """行为监测配置。"""

    aggregate_seconds: float = 300.0  # 聚合窗口（默认 5 分钟）
    baseline_days: int = 7  # 基线取过去 N 天（同一天同时段）
    min_baseline_days: int = 3  # 至少攒几天才有基线（冷启动期）
    std_multiplier: float = 2.0  # 偏离基线的标准差倍数
    zones: list[tuple[str, float, float, float, float]] = field(default_factory=list)  # 语义区域(名,x1,y1,x2,y2)归一化
    outing_min_absent_seconds: float = 600.0  # 离开画面多久（秒）算一次外出（默认 10 分钟，用于 outing_frequency 维度）
    data_dir: str | Path = "data/behavior"
    on_report: Callable[[dict[str, Any]], None] | None = None


class BehaviorMonitor:
    def __init__(self, config: BehaviorConfig | None = None) -> None:
        self.config = config or BehaviorConfig()
        self.data_dir = Path(self.config.data_dir)
        self.daily_dir = self.data_dir / "daily"
        self.daily_dir.mkdir(parents=True, exist_ok=True)

        # 当前槽的累加状态
        self._slot_index = -1
        self._slot_start_sec = 0.0
        self._active_sec = 0.0
        self._static_sec = 0.0
        self._no_person_sec = 0.0
        self._cadence_sum = 0.0
        self._cadence_n = 0
        self._grid_counts = np.zeros((GRID_N, GRID_N), dtype=np.float64)
        self._zone_counts: dict[str, float] = {z[0]: 0.0 for z in self.config.zones}
        self._last_center: tuple[float, float] | None = None
        self._last_ts: float | None = None
        self._last_date = self._today_str()
        self._current_day_active = 0.0
        self._current_day_static = 0.0
        self._current_day_no_person = 0.0
        self._current_day_cadence_sum = 0.0
        self._current_day_cadence_n = 0
        self._current_day_grid = np.zeros((GRID_N, GRID_N), dtype=np.float64)
        self._current_day_zone: dict[str, float] = {z[0]: 0.0 for z in self.config.zones}
        self._max_static_run = 0.0  # 当天最长连续静止（秒）
        self._static_run = 0.0
        self._max_no_person_run = 0.0  # 当天最长连续无人（秒）
        self._no_person_run = 0.0
        self._current_day_outing = 0.0  # 当天外出/离开画面次数（outing_frequency 维度）
        self._absence_run = 0.0  # 当前连续无人时长（秒，外出判定用）
        self._person_present = True  # 上一状态是否检测到人（外出边界检测用）
        self._slot_rows_written = 0
        # DRI 增维（每天累计，单位秒）：
        # T_idle(发呆=静止)、T_lie(躺卧)、T_absent(离视野=无人)、T_dark(暗室)
        self._current_day_idle = 0.0
        self._current_day_lie = 0.0
        self._current_day_dark = 0.0
        # 活动节律：按小时活跃秒数（rhythm_disruption 用）
        self._hourly_active = [0.0] * 24

    @staticmethod
    def _today_str() -> str:
        return datetime.now().strftime("%Y-%m-%d")

    def _slot_rows(self, date: str) -> list[dict[str, Any]]:
        """读取某天的全部槽摘要行。"""
        path = self.daily_dir / f"{date}.csv"
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _load_baseline(self, slot_index: int) -> dict[str, float] | None:
        """过去 N 天中，同一天同时段（同一 slot_index）的活跃占比均值/std。"""
        days = self._slot_rows_for_past_days(slot_index)
        if not days:
            return None
        ratios = [d["active_ratio"] for d in days]
        if len(ratios) < self.config.min_baseline_days:
            return None
        arr = np.asarray(ratios, dtype=np.float64)
        return {"mean": float(arr.mean()), "std": float(arr.std()), "n": int(len(arr))}

    def _slot_rows_for_past_days(self, slot_index: int) -> list[dict[str, Any]]:
        """收集过去 baseline_days 天内同一 slot_index 的行。"""
        today = datetime.now().date()
        rows: list[dict[str, Any]] = []
        for offset in range(1, self.config.baseline_days + 1):
            date = (today - __import__("datetime").timedelta(days=offset)).strftime("%Y-%m-%d")
            for row in self._slot_rows(date):
                if int(row["slot_index"]) == slot_index:
                    rows.append(row)
        return rows

    def update(self, meta: dict[str, Any], timestamp_sec: float) -> None:
        """每帧喂入轻量信息。meta 含 person_detected / center_x / center_y / cadence / is_active。"""
        ts = float(timestamp_sec)
        slot = int(ts / self.config.aggregate_seconds)
        if slot != self._slot_index:
            if self._slot_index >= 0:
                self._finalize_slot(self._slot_index)
            self._slot_index = slot
            self._slot_start_sec = ts
            self._active_sec = 0.0
            self._static_sec = 0.0
            self._no_person_sec = 0.0
            self._cadence_sum = 0.0
            self._cadence_n = 0
            self._grid_counts.fill(0.0)
            for k in self._zone_counts:
                self._zone_counts[k] = 0.0

        # 帧间时长（秒）—— 调用方通常逐帧，按 timestamp 差更准
        frame_dt = (ts - self._last_ts) if self._last_ts is not None else 1.0 / 25.0
        self._last_ts = ts

        cadence: float | None = meta.get("cadence")
        detected = bool(meta.get("person_detected", False))
        if not detected:
            self._no_person_sec += frame_dt
            self._no_person_run += frame_dt
            self._static_run = 0.0
            self._last_center = None
            # 外出判定：离开画面超过阈值记一次「外出/离开」，人回来才重置计数
            self._absence_run += frame_dt
            if self._person_present and self._absence_run >= self.config.outing_min_absent_seconds:
                self._current_day_outing += 1
                self._person_present = False
        else:
            self._absence_run = 0.0
            self._person_present = True
            cx, cy = meta.get("center_x", 0.5), meta.get("center_y", 0.5)
            moving = False
            if self._last_center is not None:
                dist = ((cx - self._last_center[0]) ** 2 + (cy - self._last_center[1]) ** 2) ** 0.5
                moving = dist >= ACTIVE_MOVE_THRESHOLD or bool(meta.get("is_active", False))
            else:
                moving = bool(meta.get("is_active", False))
            self._last_center = (cx, cy)
            if moving:
                self._active_sec += frame_dt
                self._static_run = 0.0
            else:
                self._static_sec += frame_dt
                self._static_run += frame_dt

            # 位置分布
            gx = min(GRID_N - 1, max(0, int(cx * GRID_N)))
            gy = min(GRID_N - 1, max(0, int(cy * GRID_N)))
            self._grid_counts[gy, gx] += frame_dt
            self._current_day_grid[gy, gx] += frame_dt
            for name, x1, y1, x2, y2 in self.config.zones:
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    self._zone_counts[name] += frame_dt
                    self._current_day_zone[name] += frame_dt
            if cadence is not None and cadence > 0:
                self._cadence_sum += float(cadence)
                self._cadence_n += 1

        # 日累计
        self._current_day_active += frame_dt if detected and moving else 0.0
        self._current_day_static += frame_dt if detected and not moving else 0.0
        self._current_day_no_person += frame_dt if not detected else 0.0
        if cadence is not None and cadence > 0:
            self._current_day_cadence_sum += float(cadence)
            self._current_day_cadence_n += 1
        self._max_static_run = max(self._max_static_run, self._static_run)
        self._max_no_person_run = max(self._max_no_person_run, self._no_person_run)
        # 活动节律：按墙钟小时累积活跃秒数
        self._hourly_active[datetime.now().hour] += frame_dt if detected and moving else 0.0

        # DRI 增维：发呆 = 静止时长；躺卧 / 暗室由调用方在 meta 中标记（由服务层计算）
        self._current_day_idle += frame_dt if detected and not moving else 0.0
        if detected and bool(meta.get("lying", False)):
            self._current_day_lie += frame_dt
        if detected and bool(meta.get("is_dark", False)):
            self._current_day_dark += frame_dt

        # 跨天：出当天报告
        today = self._today_str()
        if today != self._last_date:
            self._emit_daily_report(self._last_date)
            self._last_date = today
            self._reset_day()

    def _finalize_slot(self, slot_index: int) -> None:
        """槽结束：写一行摘要，做偏离检测。"""
        total = self._active_sec + self._static_sec + self._no_person_sec
        row = {
            "slot_index": slot_index,
            "date": self._today_str(),
            "timestamp_sec": round(self._slot_start_sec, 1),
            "active_sec": round(self._active_sec, 1),
            "static_sec": round(self._static_sec, 1),
            "no_person_sec": round(self._no_person_sec, 1),
            "active_ratio": round(self._active_sec / max(total, 1e-6), 4),
            "avg_cadence": round(self._cadence_sum / max(self._cadence_n, 1), 3),
            "grid": self._grid_counts.tolist(),
        }
        for name in self._zone_counts:
            row[f"zone_{name}"] = round(self._zone_counts[name], 1)
        self._append_row(row)
        self._slot_rows_written += 1

    def _append_row(self, row: dict[str, Any]) -> None:
        path = self.daily_dir / f"{row['date']}.csv"
        write_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _emit_daily_report(self, date: str) -> None:
        """汇总某天的行为报告 + 风险评分，回调 on_report。"""
        rows = self._slot_rows(date)
        total_sec = max(self._current_day_active + self._current_day_static + self._current_day_no_person, 1e-6)
        anomalies: list[str] = []
        risk = 0

        # 1) 活动量 vs 个人基线（用昨天同时段平均做简化基线；更细的按槽基线见 _load_baseline）
        active_ratio_day = self._current_day_active / total_sec
        # 2) 最长连续静止
        if self._max_static_run > 3 * 3600:
            anomalies.append(f"白天最长连续静止 {self._max_static_run / 3600:.1f} 小时")
            risk += 25
        # 3) 白天长时间无人
        if self._max_no_person_run > 4 * 3600:
            anomalies.append(f"白天最长连续无人 {self._max_no_person_run / 3600:.1f} 小时（可能外出或异常）")
            risk += 30
        # 4) 活动量极低
        if active_ratio_day < 0.02:
            anomalies.append("全天活动量极低")
            risk += 20

        # 5) 基线偏离（若已攒够基线天数，按当天各槽对比）
        baseline_ok = False
        dev_count = 0
        checked = 0
        for row in rows:
            slot_idx = int(row["slot_index"])
            bl = self._load_baseline(slot_idx)
            if bl is None:
                continue
            baseline_ok = True
            checked += 1
            active = float(row["active_ratio"])
            if active < bl["mean"] - self.config.std_multiplier * max(bl["std"], 0.03):
                dev_count += 1
        if baseline_ok and checked >= 6:
            dev_ratio = dev_count / checked
            if dev_ratio > 0.4:
                anomalies.append(f"活动量显著低于个人基线（{dev_ratio:.0%} 时段偏低）")
                risk += 25
        elif not rows:
            pass

        risk = min(100, risk)
        level = "低" if risk < 30 else ("中" if risk < 60 else "高")
        grid = self._current_day_grid
        grid_idx = int(np.argmax(grid)) if grid.sum() > 0 else -1
        most_zone = f"格{grid_idx // GRID_N}x{grid_idx % GRID_N}" if grid_idx >= 0 else "无"
        report = {
            "date": date,
            "active_hours": round(self._current_day_active / 3600.0, 2),
            "static_hours": round(self._current_day_static / 3600.0, 2),
            "no_person_hours": round(self._current_day_no_person / 3600.0, 2),
            "idle_hours": round(self._current_day_idle / 3600.0, 2),  # 发呆 = 静止
            "lie_hours": round(self._current_day_lie / 3600.0, 2),  # 躺卧
            "dark_hours": round(self._current_day_dark / 3600.0, 2),  # 暗室
            "avg_cadence": round(self._current_day_cadence_sum / max(self._current_day_cadence_n, 1), 3),
            "most_stayed": most_zone,
            "longest_static_hours": round(self._max_static_run / 3600.0, 2),
            "longest_no_person_hours": round(self._max_no_person_run / 3600.0, 2),
            "anomalies": anomalies,
            "risk_score": risk,
            "risk_level": level,
            "baseline_ready": baseline_ok,
        }
        print(f"[BEHAVIOR] 日报告 {date}: 活跃{report['active_hours']}h "
              f"风险分={risk}({level}) 异常{len(anomalies)}条")
        if self.config.on_report is not None:
            self.config.on_report(report)

    def _rhythm_disruption(self) -> float | None:
        """24h 活动节律紊乱度 = 夜间活跃占比（0~1，越高越紊乱）。"""
        day = sum(self._hourly_active[8:20])
        night = sum(self._hourly_active[20:24]) + sum(self._hourly_active[0:8])
        total = day + night
        if total <= 0:
            return None
        return round(night / total, 4)

    def get_daily_features(self) -> dict[str, float | None]:
        """返回当天 DRI V2 维度值（activity_level/gait_speed/daytime_lying/rhythm_disruption；None=当天无数据）。"""
        active_min = self._current_day_active / 60.0  # 活跃时长（分钟）
        lie_h = self._current_day_lie / 3600.0  # 躺卧时长（小时）
        avg_cadence = self._current_day_cadence_sum / max(self._current_day_cadence_n, 1)  # 步频（步/秒）
        gait_speed = avg_cadence * 0.5  # 步速（m/s）= 步频 × 估算步幅 0.5m
        has_obs = (self._current_day_active + self._current_day_static + self._current_day_no_person) > 0
        return {
            "activity_level": round(active_min, 1) if self._current_day_active > 0 else None,
            "daytime_lying": round(lie_h, 2) if self._current_day_lie > 0 else None,
            "gait_speed": round(gait_speed, 3) if self._current_day_cadence_n > 0 else None,
            "rhythm_disruption": self._rhythm_disruption(),
            "outing_frequency": round(self._current_day_outing, 1) if has_obs else None,
        }

    def _reset_day(self) -> None:
        self._current_day_active = 0.0
        self._current_day_static = 0.0
        self._current_day_no_person = 0.0
        self._current_day_cadence_sum = 0.0
        self._current_day_cadence_n = 0
        self._current_day_grid.fill(0.0)
        for k in self._current_day_zone:
            self._current_day_zone[k] = 0.0
        self._max_static_run = 0.0
        self._static_run = 0.0
        self._max_no_person_run = 0.0
        self._no_person_run = 0.0
        self._current_day_idle = 0.0
        self._current_day_lie = 0.0
        self._current_day_dark = 0.0
        self._hourly_active = [0.0] * 24
        self._current_day_outing = 0.0
        self._absence_run = 0.0
        self._person_present = True
