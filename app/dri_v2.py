"""PreFall DRI V2：纵向心理行为风险指数（DRI_B）。

设计原则
--------
1. DRI_B 与视听心理模型 P_AV 分层：不再把 I_flat / R_neg / F0_std 二次加权。
2. 八维行为指标按 4 个一级域组织，当前无正式专家 AHP 结果时采用等权先验：
   4 个一级域各 0.25；每域 2 个指标各占 0.50，因此 8 个指标各 0.125。
3. 风险不是固定 normal/abnormal 阈值线性映射，而是相对个人稳健基线（Median + MAD）的偏离。
4. 传感器/数据缺失时只对有效维度动态归一化，并显式输出 coverage，禁止把低覆盖度分数伪装成完整 DRI。
5. 30/55/75 仅保留为当前工程显示阈值，未经过真实量表标签校准前不得表述为医学诊断阈值。

V2 八维
-------
D1 activity_level       日常活动量（下降为风险）
D2 gait_speed           步态/移动能力（下降为风险）
D3 daytime_lying        日间异常躺卧时长（上升为风险）
D4 sleep_fragmentation  睡眠碎片化（上升为风险）
D5 outing_frequency     外出/社会参与频次（下降为风险；必须有可靠出入/多点位数据）
D6 speech_interaction   言语互动量（下降为风险；仅统计互动量，不使用情绪分类结果）
D7 rhythm_disruption    24 h 活动节律紊乱度（上升为风险）
D8 light_rhythm_abnormal 光照节律异常度（上升为风险；需可靠 lux/光照传感数据）

兼容接口
--------
dri = DRIModule(person_id="elder_001", available_sensors={...})
report = dri.evaluate_daily({...})

推荐工作流
----------
- 每天先用 update_baseline()/evaluate_daily(update_baseline=True) 保存日特征。
- 至少累计 baseline_min_days 个有效日后，相关维度才进入正式 DRI 计算。
- 若当天处于明确异常/告警期，可 evaluate_daily(..., update_baseline=False) 冻结基线。
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd


# -------- 数据源/传感器标识 --------
SENSOR_LIVING_ROOM = "living_room"          # 客厅/公共区域行为检测
SENSOR_GAIT = "gait"                        # 步态/移动能力模块
SENSOR_BEDROOM = "bedroom"                  # 睡眠监测
SENSOR_ENTRY = "entry"                      # 门磁/出入事件/可靠多点位外出判断
SENSOR_INTERACTION = "interaction_audio"    # 言语互动量，不读取情绪判别结果
SENSOR_ACTIVITY_24H = "activity_24h"        # 多时段活动序列/节律统计
SENSOR_LIGHT = "light"                      # lux/可靠光照设备

WEIGHT_VERSION = "dri-v2-equal-prior-2026-08"
BASELINE_VERSION = "median-mad-v1"
RISK_MAP_VERSION = "sigmoid-v1"
THRESHOLD_VERSION = "engineering-30-55-75-uncalibrated"

# 当前只是产品显示阈值；后续必须使用 PHQ-9/GDS 等真实标签校准。
LEVELS = [
    (30.0, 1, "低风险", {
        "headline": "状态平稳",
        "body": "当前长期行为模式未见明显异常偏离。",
        "voice": "",
        "action": "维持常规监测",
        "contact": "无",
    }),
    (55.0, 2, "关注", {
        "headline": "建议关注",
        "body": "近期部分行为指标偏离个人日常水平，建议继续观察趋势。",
        "voice": "",
        "action": "记录事件并关注连续变化",
        "contact": "App 推送",
    }),
    (75.0, 3, "较高风险", {
        "headline": "建议主动关怀",
        "body": "近期多项行为指标持续偏离个人基线，建议家人主动沟通并结合量表评估。",
        "voice": "",
        "action": "建议关怀并进行 PHQ-9/GDS 等量表评估",
        "contact": "App 推送 + 关怀建议",
    }),
    (float("inf"), 4, "高风险", {
        "headline": "建议尽快核实状态",
        "body": "长期行为模式出现较明显异常偏离，建议尽快人工核实，并在需要时寻求专业评估。",
        "voice": "",
        "action": "人工核实 + 专业评估建议",
        "contact": "App 推送 + 家属联系",
    }),
]


@dataclass
class DRIDimension:
    key: str
    name: str
    domain: str
    weight: float
    sensor: str
    direction: str  # higher / lower
    unit: str = ""
    min_scale: float = 1.0  # MAD≈0 时防止除零/无限放大，按指标单位设置
    sigmoid_k: float = 1.2
    sigmoid_c: float = 1.5

    value: float | None = field(default=None, init=False)
    baseline_median: float | None = field(default=None, init=False)
    baseline_mad: float | None = field(default=None, init=False)
    robust_scale: float | None = field(default=None, init=False)
    deviation_z: float | None = field(default=None, init=False)
    risk: float | None = field(default=None, init=False)
    status: str = field(default="pending", init=False)
    baseline_days: int = field(default=0, init=False)

    def reset_runtime(self) -> None:
        self.value = None
        self.baseline_median = None
        self.baseline_mad = None
        self.robust_scale = None
        self.deviation_z = None
        self.risk = None
        self.status = "pending"
        self.baseline_days = 0

    def evaluate(
        self,
        value: float | None,
        baseline_values: list[float],
        baseline_min_days: int,
    ) -> None:
        self.reset_runtime()
        self.value = value
        self.baseline_days = len(baseline_values)

        if value is None:
            self.status = "missing_value"
            return
        if len(baseline_values) < baseline_min_days:
            self.status = "insufficient_baseline"
            return

        s = pd.Series(baseline_values, dtype="float64").dropna()
        if len(s) < baseline_min_days:
            self.status = "insufficient_baseline"
            self.baseline_days = len(s)
            return

        median = float(s.median())
        mad = float((s - median).abs().median())
        robust_scale = max(1.4826 * mad, self.min_scale)

        raw_z = (float(value) - median) / robust_scale
        # 统一成“越大越危险”的 q。
        q = raw_z if self.direction == "higher" else -raw_z
        # Sigmoid 映射到 0~1。q=0（处于个人中位基线）时风险约为 0.142；
        # 后续 k/c 应由真实标签校准，而不是当作医学常数。
        risk = 1.0 / (1.0 + math.exp(-self.sigmoid_k * (q - self.sigmoid_c)))

        self.baseline_median = median
        self.baseline_mad = mad
        self.robust_scale = robust_scale
        self.deviation_z = q
        self.risk = min(1.0, max(0.0, risk))
        self.status = "ok"


def build_default_dimensions() -> list[DRIDimension]:
    """无专家 AHP 结果时采用 8 维等权 0.125。"""
    w = 0.125
    return [
        DRIDimension("activity_level", "日常活动量", "心理运动/活动", w,
                     SENSOR_LIVING_ROOM, "lower", unit="min/day", min_scale=10.0),
        DRIDimension("gait_speed", "步态/移动能力", "心理运动/活动", w,
                     SENSOR_GAIT, "lower", unit="m/s", min_scale=0.05),
        DRIDimension("daytime_lying", "日间异常躺卧时长", "睡眠/休息", w,
                     SENSOR_LIVING_ROOM, "higher", unit="h/day", min_scale=0.25),
        DRIDimension("sleep_fragmentation", "睡眠碎片化", "睡眠/休息", w,
                     SENSOR_BEDROOM, "higher", unit="events/h", min_scale=0.25),
        DRIDimension("outing_frequency", "外出/社会参与频次", "社会交往", w,
                     SENSOR_LIVING_ROOM, "lower", unit="times/day", min_scale=0.5),
        DRIDimension("speech_interaction", "言语互动量", "社会交往", w,
                     SENSOR_INTERACTION, "lower", unit="min/day", min_scale=5.0),
        DRIDimension("rhythm_disruption", "24 h活动节律紊乱度", "昼夜节律/环境", w,
                     SENSOR_ACTIVITY_24H, "higher", unit="index", min_scale=0.05),
        DRIDimension("light_rhythm_abnormal", "光照节律异常度", "昼夜节律/环境", w,
                     SENSOR_LIGHT, "higher", unit="index", min_scale=0.05),
    ]


class DRIModule:
    """DRI V2：个人纵向行为偏离风险（DRI_B）。"""

    def __init__(
        self,
        person_id: str = "default",
        available_sensors: dict[str, bool] | None = None,
        data_dir: str | Path = "data/dri_v2",
        tts_provider: Callable[[str], None] | None = None,
        baseline_min_days: int = 7,
        baseline_window_days: int = 28,
        weight_overrides: dict[str, float] | None = None,
    ) -> None:
        self.person_id = str(person_id)
        self.dimensions = build_default_dimensions()
        self.baseline_min_days = max(3, int(baseline_min_days))
        self.baseline_window_days = max(self.baseline_min_days, int(baseline_window_days))

        # 默认仅启用客厅行为数据。注意：仅客厅摄像头时 coverage 很低，
        # 系统可以给“有限维度风险”，但不应声称是完整可靠的 8 维 DRI。
        self.available_sensors = {
            SENSOR_LIVING_ROOM: True,
            SENSOR_GAIT: False,
            SENSOR_BEDROOM: False,
            SENSOR_ENTRY: False,
            SENSOR_INTERACTION: False,
            SENSOR_ACTIVITY_24H: False,
            SENSOR_LIGHT: False,
        }
        if available_sensors:
            self.available_sensors.update(available_sensors)

        if weight_overrides:
            self._apply_weights(weight_overrides)

        self.data_dir = Path(data_dir) / self.person_id
        self.history_path = self.data_dir / "history.csv"
        self.feature_history_path = self.data_dir / "daily_features.csv"
        self.tts_provider = tts_provider
        self._day_samples: dict[str, list[float]] = {}
        self._day_date: str | None = None

    # ---------- 权重 ----------
    def _apply_weights(self, weights: dict[str, float]) -> None:
        """允许后续注入 AHP/数据校准权重；自动归一化到和为 1。"""
        known = {d.key for d in self.dimensions}
        cleaned = {k: float(v) for k, v in weights.items() if k in known and float(v) >= 0}
        if not cleaned:
            return
        total = sum(cleaned.get(d.key, d.weight) for d in self.dimensions)
        if total <= 0:
            raise ValueError("DRI 权重总和必须大于 0")
        for d in self.dimensions:
            d.weight = cleaned.get(d.key, d.weight) / total

    # ---------- 当日采样 ----------
    def record_sample(self, values: dict[str, float | None]) -> None:
        today = time.strftime("%Y-%m-%d")
        if self._day_date != today:
            self._day_date = today
            self._day_samples.clear()
        valid_keys = {d.key for d in self.dimensions}
        for k, v in values.items():
            if k not in valid_keys or v is None:
                continue
            self._day_samples.setdefault(k, []).append(float(v))

    def _aggregate_day_values(self) -> dict[str, float]:
        """日内采样默认取中位数，避免一次极端值把整天风险拉满。

        若上游已有严谨日聚合（推荐），直接通过 evaluate_daily(daily_values) 传入即可。
        """
        out: dict[str, float] = {}
        for k, vals in self._day_samples.items():
            if vals:
                out[k] = float(pd.Series(vals, dtype="float64").median())
        return out

    def _reset_day_samples(self) -> None:
        self._day_samples.clear()
        self._day_date = time.strftime("%Y-%m-%d")

    def sensor_ready(self, sensor: str) -> bool:
        return bool(self.available_sensors.get(sensor, False))

    # ---------- 基线 ----------
    def _load_feature_history(self) -> pd.DataFrame:
        if not self.feature_history_path.exists():
            return pd.DataFrame()
        try:
            df = pd.read_csv(self.feature_history_path)
            if "date" in df.columns:
                df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date")
            return df
        except Exception:  # noqa: BLE001
            return pd.DataFrame()

    def _baseline_values(self, key: str, before_date: str | None = None) -> list[float]:
        df = self._load_feature_history()
        if df.empty or key not in df.columns:
            return []
        if before_date is not None and "date" in df.columns:
            df = df[df["date"].astype(str) < str(before_date)]
        vals = pd.to_numeric(df[key], errors="coerce").dropna().tail(self.baseline_window_days)
        return [float(x) for x in vals.tolist()]

    def update_baseline(self, values: dict[str, float | None], date: str | None = None) -> None:
        """保存一个有效日的特征，用于未来日期建立个人基线。

        调用者应在明确异常/告警期将 update_baseline=False，以避免异常状态被学习成“新正常”。
        """
        day = date or time.strftime("%Y-%m-%d")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        valid_keys = [d.key for d in self.dimensions]

        old = self._load_feature_history()
        row: dict[str, Any] = {"date": day}
        for key in valid_keys:
            v = values.get(key)
            row[key] = float(v) if v is not None else None
        new_row = pd.DataFrame([row])
        df = pd.concat([old, new_row], ignore_index=True) if not old.empty else new_row
        df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date")
        df.to_csv(self.feature_history_path, index=False, encoding="utf-8-sig")

    # ---------- 核心评估 ----------
    def evaluate(
        self,
        values: dict[str, float | None],
        date: str | None = None,
        update_baseline: bool = False,
    ) -> dict[str, Any]:
        day = date or time.strftime("%Y-%m-%d")
        active_weight = 0.0
        weighted_risk_sum = 0.0
        active_n = 0
        dims_out: list[dict[str, Any]] = []

        for dim in self.dimensions:
            value = values.get(dim.key)
            if not self.sensor_ready(dim.sensor):
                dim.reset_runtime()
                dim.status = "sensor_unavailable"
            else:
                baseline_values = self._baseline_values(dim.key, before_date=day)
                dim.evaluate(value, baseline_values, self.baseline_min_days)

            if dim.status == "ok" and dim.risk is not None:
                active_weight += dim.weight
                weighted_risk_sum += dim.risk * dim.weight
                active_n += 1

            dims_out.append({
                "key": dim.key,
                "name": dim.name,
                "domain": dim.domain,
                "weight": round(dim.weight, 6),
                "sensor": dim.sensor,
                "status": dim.status,
                "value": round(dim.value, 4) if dim.value is not None else None,
                "unit": dim.unit,
                "baseline_days": dim.baseline_days,
                "baseline_median": round(dim.baseline_median, 4) if dim.baseline_median is not None else None,
                "baseline_mad": round(dim.baseline_mad, 4) if dim.baseline_mad is not None else None,
                "robust_scale": round(dim.robust_scale, 4) if dim.robust_scale is not None else None,
                "deviation_z": round(dim.deviation_z, 4) if dim.deviation_z is not None else None,
                "risk": round(dim.risk, 4) if dim.risk is not None else None,
                # active 后真正参与当天分数的动态权重
                "effective_weight": None,
            })

        coverage = min(1.0, max(0.0, active_weight))
        if active_weight > 0:
            score = weighted_risk_sum / active_weight * 100.0
            for item in dims_out:
                if item["status"] == "ok":
                    item["effective_weight"] = round(float(item["weight"]) / active_weight, 6)
        else:
            score = None

        if score is None:
            level = 0
            level_name = "暂不可评估"
            care = {
                "headline": "数据尚不足",
                "body": "当前有效维度或个人基线不足，暂不输出完整 DRI 风险等级。",
                "voice": "",
                "action": "继续采集个人基线",
                "contact": "无",
            }
        else:
            score = round(min(100.0, max(0.0, score)), 1)
            level, level_name, template = self._level_of(score)
            care = dict(template)

        report: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "date": day,
            "person_id": self.person_id,
            "model": "DRI_B",
            "dri_score": score,
            "level": level,
            "level_name": level_name,
            "care": care,
            "care_text": care.get("body", ""),
            "voice_text": care.get("voice", ""),
            "active_dimensions": active_n,
            "total_dimensions": len(self.dimensions),
            "coverage": round(coverage, 4),
            "coverage_percent": round(coverage * 100.0, 1),
            "coverage_label": self._coverage_label(coverage),
            "active_weight": round(active_weight, 4),  # 兼容旧字段；语义等同 coverage
            "dimensions": dims_out,
            "sensors": dict(self.available_sensors),
            "baseline": {
                "method": "median_mad",
                "min_days": self.baseline_min_days,
                "window_days": self.baseline_window_days,
                "version": BASELINE_VERSION,
            },
            "weight_version": WEIGHT_VERSION,
            "risk_map_version": RISK_MAP_VERSION,
            "threshold_version": THRESHOLD_VERSION,
            "threshold_note": "30/55/75 为当前工程显示阈值，尚未用真实量表标签完成临床校准。",
            "trend": self._trend(current_score=score),
            # 视听模型不得在此处重复计权；由更上层融合模块读取 P_AV 与 DRI_B。
            "fusion_note": "DRI_B 与视听心理概率 P_AV 分层输出；当前模块不直接进行人工比例融合。",
        }

        self._append_history(report)
        if update_baseline:
            self.update_baseline(values, date=day)

        if self.tts_provider is not None and report["voice_text"]:
            try:
                self.tts_provider(report["voice_text"])
            except Exception:  # noqa: BLE001
                pass
        return report

    def evaluate_daily(
        self,
        daily_values: dict[str, float | None] | None = None,
        date: str | None = None,
        update_baseline: bool = False,
    ) -> dict[str, Any]:
        """每日评估：上游日汇总优先，日内 record_sample 作为补充。"""
        values = self._aggregate_day_values()
        values.update(dict(daily_values or {}))
        report = self.evaluate(values, date=date, update_baseline=update_baseline)
        self._reset_day_samples()
        return report

    # ---------- 历史 / 趋势 ----------
    def _append_history(self, report: dict[str, Any]) -> None:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            write_header = not self.history_path.exists()
            with self.history_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow([
                        "date", "dri_score", "level", "level_name",
                        "active_dimensions", "total_dimensions", "coverage",
                        "weight_version", "baseline_version",
                    ])
                writer.writerow([
                    report["date"], report["dri_score"], report["level"], report["level_name"],
                    report["active_dimensions"], report["total_dimensions"], report["coverage"],
                    report["weight_version"], report["baseline"]["version"],
                ])
        except OSError:
            pass

    def _trend(self, current_score: float | None = None) -> dict[str, Any]:
        """返回包含当前估计值的近 7 日趋势；数据不足时明确标记。"""
        scores: list[float] = []
        try:
            if self.history_path.exists():
                df = pd.read_csv(self.history_path)
                if not df.empty:
                    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date")
                    vals = pd.to_numeric(df["dri_score"], errors="coerce").dropna().tail(6)
                    scores = [float(x) for x in vals.tolist()]
        except Exception:  # noqa: BLE001
            scores = []

        if current_score is not None:
            scores.append(float(current_score))
        scores = scores[-7:]
        if len(scores) < 2:
            return {"available": False, "days": len(scores)}

        delta = scores[-1] - scores[-2]
        # 连续严格上升次数，不把“持平”算作恶化。
        rising = 0
        for i in range(len(scores) - 1, 0, -1):
            if scores[i] > scores[i - 1]:
                rising += 1
            else:
                break

        # 简单 7 日斜率，便于上层后续与 P_AV 一起做校准融合。
        n = len(scores)
        x_mean = (n - 1) / 2.0
        y_mean = sum(scores) / n
        denom = sum((i - x_mean) ** 2 for i in range(n))
        slope = 0.0 if denom == 0 else sum((i - x_mean) * (scores[i] - y_mean) for i in range(n)) / denom

        return {
            "available": True,
            "days": n,
            "score_yesterday": round(scores[-2], 1),
            "delta": round(delta, 1),
            "delta_text": (
                f"较昨日上升 {abs(delta):.1f} 分" if delta > 3
                else f"较昨日下降 {abs(delta):.1f} 分" if delta < -3
                else "与昨日基本持平"
            ),
            "rising_days": rising,
            "slope_7d": round(slope, 4),
            "trend_text": (
                f"风险连续 {rising} 天上升，建议重点关注" if rising >= 3
                else f"近 {rising} 天风险上升" if rising >= 1
                else "近期未见连续上升"
            ),
        }

    @staticmethod
    def _coverage_label(coverage: float) -> str:
        if coverage >= 0.75:
            return "高"
        if coverage >= 0.50:
            return "中"
        if coverage > 0:
            return "低"
        return "无"

    @staticmethod
    def _level_of(score: float) -> tuple[int, str, dict[str, str]]:
        for threshold, level, name, template in LEVELS:
            if score < threshold:
                return level, name, template
        return 4, "高风险", LEVELS[-1][3]

    def describe(self) -> str:
        ready = [d.key for d in self.dimensions if self.sensor_ready(d.sensor)]
        enabled = [k for k, v in self.available_sensors.items() if v]
        base = self._load_feature_history()
        baseline_days = 0 if base.empty else len(base)
        return (
            f"DRI V2 (DRI_B) 就绪，person_id={self.person_id}，"
            f"启用数据源: {', '.join(enabled) if enabled else '无'}；"
            f"可采集维度: {', '.join(ready) if ready else '无'}；"
            f"当前历史有效日约 {baseline_days} 天，正式评估最低基线 {self.baseline_min_days} 天。"
        )


# -------- 可选：上层融合接口（有真实标签校准参数后再启用） --------
def calibrated_fusion(
    p_av: float,
    dri_b_7d: float,
    trend_7d: float,
    beta0: float,
    beta1: float,
    beta2: float,
    beta3: float,
) -> float:
    """使用真实标签拟合出的 Logistic 参数融合 P_AV 与 DRI_B。

    注意：beta 参数必须来自 subject-wise 训练/验证，不提供任何拍脑袋默认值。
    """
    eps = 1e-6
    p = min(1.0 - eps, max(eps, float(p_av)))
    logit_p = math.log(p / (1.0 - p))
    z = beta0 + beta1 * logit_p + beta2 * (float(dri_b_7d) / 100.0) + beta3 * float(trend_7d)
    return 1.0 / (1.0 + math.exp(-z))
