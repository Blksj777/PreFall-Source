from __future__ import annotations

"""实时跌倒检测与告警服务。

这个模块把「YOLO Pose + LSTM 滑窗推理 + 状态机确认 + 告警事件回调」封装成
一个常驻服务类 FallAlertService，供外部（例如负责摄像头取流和通知的一方）直接
import 后调用。

典型用法：

    from app.fall_alert_service import FallAlertService

    def handle_alert(alert):
        # 在这里对接短信 / App 推送 / 电话等通知
        print(alert.timestamp, alert.confidence, alert.snapshot)

    service = FallAlertService(
        pose_model="models/yolo26x-pose.pt",
        lstm_model="models/fall_lstm/fall_lstm_best.pt",
        on_alert=handle_alert,
    )
    service.run(source="rtsp://...")

核心推理逻辑复用 scripts/inference/run_fall_lstm_on_video.py 中已经验证过的
LSTM 滑窗方法，这里只额外补上「持续运行 + 实时确认 + 告警回调」这一层。
"""

import argparse
import csv
import json
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
FEATURES_DIR = BASE_DIR / "scripts" / "features"
for path in (str(APP_DIR), str(FEATURES_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from fall_lstm_model import FallLSTM  # noqa: E402
from export_yolo_pose_features import build_row, select_person, select_persons  # noqa: E402
from environment_monitor import (  # noqa: E402
    EnvironmentThresholds,
    analyze_frame as analyze_environment_frame,
    summarize_environment,
)
from home_safety_monitor import (  # noqa: E402
    HomeSafetyThresholds,
    analyze_home_safety_frame,
    parse_yolo_objects,
    summarize_home_safety,
)
from fall_precursor import (  # noqa: E402
    PrecursorConfig,
    PrecursorDetector,
    PrecursorResult,
    detect_danger_zones,
)
from personalization import (  # noqa: E402
    PersonalizationConfig,
    SampleCollector,
    calibrate_config,
    compute_baseline,
)
from frame_stability import (  # noqa: E402
    compute_motion_score,
    is_scene_changed,
    is_stable,
    scene_similarity,
)
from precursor_finetune import PrecursorSampleCollector  # noqa: E402
from behavior_monitor import BehaviorConfig, BehaviorMonitor  # noqa: E402
from dri_v2 import DRIModule  # noqa: E402
from report_store import ReportStore  # noqa: E402
from fall_risk_predictor import FallRiskConfig, FallRiskPredictor, compute_window_metrics  # noqa: E402
from event_schema import (  # noqa: E402
    enrich_alert,
    enrich_behavior,
    enrich_device,
    enrich_environment,
    enrich_fall_risk,
    enrich_psychological,
)

# 躺卧判定：人体框宽高比大于该值视为横躺（DRI 的 T_lie 维度用）
LIE_RATIO_THRESHOLD = 1.4
# 暗室判定：画面灰度均值低于该值视为暗环境（DRI 的 T_dark 维度用）
DARK_BRIGHTNESS_THRESHOLD = 40.0
LIVE_STREAM_PREFIXES = ("rtsp", "rtmp", "http", "https")

DEFAULT_POSE_MODEL = BASE_DIR / "models" / "yolo26x-pose.pt"
DEFAULT_LSTM_MODEL = BASE_DIR / "models" / "fall_lstm" / "fall_lstm_best.pt"
DEFAULT_OBJECT_MODEL = BASE_DIR / "models" / "yolo26s.pt"
DEFAULT_PRECURSOR_MODEL = BASE_DIR / "models" / "precursor_lstm" / "fall_lstm_best.pt"
DEFAULT_EVENT_DIR = BASE_DIR / "events"
DEFAULT_PERSONALIZATION_DIR = BASE_DIR / "data" / "personalization"
DEFAULT_PRECURSOR_SAMPLE_DIR = BASE_DIR / "data" / "personalization" / "precursor_samples"
DEFAULT_BEHAVIOR_DIR = BASE_DIR / "data" / "behavior"

# 与 scripts/common/fall_dataset_utils.py 保持一致的特征列定义。
# 复制一份到这里是为了让服务模块对脚本目录尽量少依赖，方便单独打包。
KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

LSTM_FEATURE_COLUMNS = [
    column
    for name in KEYPOINT_NAMES
    for column in (
        f"pose_{name}_x_norm",
        f"pose_{name}_y_norm",
        f"pose_{name}_conf",
    )
] + [
    "body_angle_from_vertical",
    "trunk_angle_from_vertical",
    "bbox_area_ratio",
]


@dataclass
class AlertConfig:
    """跌倒告警与环境检测相关配置。

    所有可调参数都集中在这里，方便调试时直接改代码里的默认值，
    或实例化时按需覆盖。
    """

    # ---- 跌倒检测 ----
    threshold: float = 0.85  # LSTM 跌倒概率阈值，超过即判定为跌倒
    confirm_seconds: float = 1.0  # 连续判定跌倒达到该时长才触发告警
    cooldown_seconds: float = 20.0  # 两次告警之间的最小间隔
    window_sec: float = 3.0  # LSTM 输入窗口时长
    time_steps: int = 60  # 窗口内重采样时间点数
    min_detected_ratio: float = 0.35  # 窗口内人体检测比例下限
    frame_step: int = 1  # 抽帧步长，1 表示逐帧
    fallback_fps: float = 20.0  # 无法读取视频 FPS 时的回退值
    clip_seconds: float = 6.0  # 告警前缓存视频长度
    post_alert_clip_seconds: float = 5.0  # 告警后继续录制多久，用于形成完整摔倒回看视频
    person_conf: float = 0.45  # YOLO Pose 人体置信度阈值
    keypoint_conf: float = 0.35  # 关键点置信度阈值

    # ---- 环境检测（低频，定时采样） ----
    env_check_interval_seconds: float = 60.0  # 每隔多少秒触发一次环境检测
    env_sample_frames: int = 20  # 每次采样多少帧算一次报告
    env_object_conf: float = 0.35  # 居家风险物体检测置信度阈值

    # ---- 画面静止闸门（云台转动防护） ----
    motion_gate_enabled: bool = True  # 是否启用云台转动防护；消融实验可关闭
    motion_threshold: float = 0.15  # 画面显著变化像素占比，超过视为云台转动中
    scene_change_threshold: float = 25.0  # 场景平均差异超过该值视为「转到新方向」
    stable_grace_frames: int = 5  # 转动停止后连续稳定多少帧才恢复分析

    # ---- 前兆检测（默认关闭：前兆预警功能已摘除，只保留步频信号供行为监测） ----
    precursor_threshold: float = 0.25  # 前兆 LSTM 概率阈值（低阈值，配确认机制压误报）
    precursor_confirm_frames: int = 3  # 连续 N 个窗口概率超阈值才触发模型前兆
    precursor_cooldown_seconds: float = 15.0  # 模型前兆触发后的冷却时间
    precursor_mode: str = "off"  # off=关闭前兆预警；auto/model/rule/hybrid=恢复（需重新评估准确性）

    # ---- 前兆微调数据收集 ----
    finetune_sample_enabled: bool = True  # 是否自动收集正常窗口(用于个性化微调)
    finetune_sample_target: int = 500  # 攒够多少个正常窗口提示可微调
    finetune_sample_max_prob: float = 0.2  # 跌倒概率低于此值才视为正常窗口（收紧：0.3→0.2）
    finetune_sample_max_precursor_prob: float = 0.15  # 前兆概率低于此值才收集（收紧：0.2→0.15）
    finetune_sample_max_risk: float = 30.0  # 规则版风险分低于此值才收集（新增：排除规则版高风险帧）

    # ---- 性能优化（无损，不影响检测效果） ----
    use_half: bool = False  # FP16 半精度。实测 ultralytics+torch2.11+Windows 下 YOLO FP16 反而慢 4 倍，
    # 故默认关闭；换 TensorRT 或 Linux 环境可自行开启。CPU 设备始终自动回退 FP32。
    async_reading: bool = True  # 取流/推理异步（reader 线程读帧 + 主线程推理）。实时流(RTSP/HTTP)收益大，
    # 本地文件有少量线程开销，调试可 --no-async。
    static_interval: int = 5  # 画面静止且无人时，每 N 帧推理一次；0 表示不降频

    # ---- 心理模块（低频，可插拔特征源） ----
    mental_check_interval_seconds: float = 300.0  # 心理评估触发间隔（表情是慢信号，低频即可）
    mental_feature_window: int = 26  # 特征序列长度（与心理模型 feature_max_len 一致）
    mental_enabled: bool = True  # 挂了 mental_assessor 时，是否启用内置 OpenFace 特征源（False 则必须外部 provider）
    mental_face_frames: int = 10  # 每次评估用多少帧（OpenFace 逐帧较慢，10 帧平衡速度与信息量）
    mental_face_sample_every: int = 15  # 帧缓冲抽帧间隔（25fps 下每 0.6s 存 1 帧）
    mental_audio_enabled: bool = True  # 心理评估时是否同时提取音频（MFCCs 两路 + F0_std；仅本地媒体文件，RTSP 待接入）

    # ---- 言语互动量（DRI speech_interaction 维度，独立于心理模块） ----
    speech_interaction_enabled: bool = True  # 是否启用言语互动量采样（ffmpeg 拆音轨 + VAD 语音占比）
    speech_sample_interval_seconds: float = 300.0  # 每 5 分钟采样一次音频
    speech_sample_duration: float = 30.0  # 每次拉取音频时长（秒），用其语音占比外推到整个采样间隔

    # ---- 跌倒风险预测（步频/步态为主，60 秒窗口 + 个人基线；DRI 作为低权重辅助分） ----
    fall_risk_enabled: bool = True  # 是否启用跌倒预测模块（复用同一条 YOLO Pose 序列，不额外推理）
    fall_risk_baseline_dir: str | Path = BASE_DIR / "data" / "fall_risk"  # 个人基线目录（多人按 person_{id}/ 分目录）


@dataclass
class FallAlert:
    """一次确认的跌倒告警事件，通过 on_alert 回调传给外部。"""

    event_id: str  # 告警事件 ID，用于关联后续视频完成通知
    timestamp: str  # 告警发生的本地时间字符串
    timestamp_sec: float  # 相对视频流的秒数
    confidence: float  # 触发告警时的最高跌倒概率
    segment_start_sec: float  # 本次疑似跌倒区间开始秒数
    segment_end_sec: float  # 本次疑似跌倒区间结束秒数
    snapshot: Path | None  # 告警截图
    clip: Path | None  # 完整摔倒回看视频路径（告警后后台写入，初次回调时可能仍在生成）
    person_id: int | None = None  # 触发告警的人（track_id），多人监护时用于区分
    clip_status: str = "recording"  # recording/completed/failed
    pre_clip_seconds: float = 0.0
    post_clip_seconds: float = 0.0


@dataclass
class _PendingAlertClip:
    event_id: str
    person_id: int | None
    clip_path: Path
    fps: float
    frames: list[np.ndarray]
    remaining_frames: int
    started_at: str
    confidence: float
    snapshot: Path | None


class _PersonState:
    """单个被跟踪者的独立状态（多人监护用）。

    每人一套：LSTM 窗口缓冲、跌倒状态机、前兆检测器、微调/个性化收集器。
    数据按人隔离，互不串扰。
    """

    def __init__(
        self,
        track_id: int | None,
        config: AlertConfig,
        precursor_config: PrecursorConfig,
        danger_zones: list[tuple[float, float, float, float]],
    ) -> None:
        self.track_id = track_id
        self.recent_rows: deque[dict[str, Any]] = deque(maxlen=0)  # run() 里按 fps 设置
        self.state_machine = _FallStateMachine(
            confirm_seconds=config.confirm_seconds,
            cooldown_seconds=config.cooldown_seconds,
        )
        self.precursor = PrecursorDetector(config=precursor_config, danger_zones=danger_zones)
        self.clip_frames: deque[np.ndarray] = deque(maxlen=0)  # run() 里按 fps 设置
        self.sample_collector: PrecursorSampleCollector | None = None
        self.collector: SampleCollector | None = None
        self.last_finetune_sample_at: float | None = None
        self.precursor_confirm_count = 0
        self.precursor_last_alert_at: float | None = None
        self.latest_row: dict[str, Any] | None = None
        self.latest_precursor_result: PrecursorResult | None = None
        self.fall_risk: FallRiskPredictor | None = None  # 跌倒预测（每人独立步态基线）


@dataclass
class _FallStateMachine:
    """基于连续跌倒判定的实时确认状态机。

    逻辑：当 LSTM 连续判定跌倒达到 confirm_seconds 后触发告警；一旦出现非跌倒帧
    就重置连续区间。cooldown_seconds 内不重复触发。
    """

    confirm_seconds: float
    cooldown_seconds: float
    segment_start: float | None = field(default=None, init=False)
    segment_end: float | None = field(default=None, init=False)
    segment_max_prob: float = field(default=0.0, init=False)
    last_alert_at: float = field(default=-float("inf"), init=False)

    def update(
        self, timestamp_sec: float, is_fall: bool, probability: float
    ) -> tuple[bool, float | None, float | None, float]:
        if is_fall:
            if self.segment_start is None:
                self.segment_start = timestamp_sec
                self.segment_max_prob = probability
            self.segment_end = timestamp_sec
            self.segment_max_prob = max(self.segment_max_prob, probability)
            duration = self.segment_end - self.segment_start
            if duration >= self.confirm_seconds and (timestamp_sec - self.last_alert_at) >= self.cooldown_seconds:
                self.last_alert_at = timestamp_sec
                return True, self.segment_start, self.segment_end, self.segment_max_prob
            return False, None, None, self.segment_max_prob

        self.segment_start = None
        self.segment_end = None
        self.segment_max_prob = 0.0
        return False, None, None, 0.0


class _FrameReader(threading.Thread):
    """独立线程读取视频帧，放入有界队列，主线程从队列取帧推理。

    好处：读帧（尤其网络流）和推理并行，消除互相等待。
    策略：
    - 实时流（RTSP/HTTP/摄像头）：队列满时丢最旧帧保持实时，不累积延迟；
    - 本地文件：阻塞入队（背压），保证不丢帧（帧连续性对画面闸门/窗口重要）。
    时间戳由帧序号保证，丢帧后时间正确跳跃，不会错乱。
    """

    def __init__(
        self,
        capture: cv2.VideoCapture,
        source: Any,
        out_queue: queue.Queue,
        stop_event: threading.Event,
        drop_old: bool,
        on_stream_status: Callable[[bool], None] | None = None,
    ) -> None:
        super().__init__(daemon=True)
        self.capture = capture
        self.source = source
        self.out_queue = out_queue
        self.stop_event = stop_event
        self.drop_old = drop_old
        self.on_stream_status = on_stream_status
        self._was_offline = False

    def run(self) -> None:
        idx = 0
        try:
            while not self.stop_event.is_set():
                ok, frame = self.capture.read()
                if not ok:
                    # 断流重连：释放旧流，等待后重新打开，不退出主循环
                    if not self._was_offline:
                        self._was_offline = True
                        if self.on_stream_status is not None:
                            self.on_stream_status(False)
                    self.capture.release()
                    if self.stop_event.is_set():
                        break
                    time.sleep(3)
                    self.capture = cv2.VideoCapture(self.source)
                    if not self.capture.isOpened():
                        continue
                    # 重连成功，恢复在线
                    if self._was_offline:
                        self._was_offline = False
                        if self.on_stream_status is not None:
                            self.on_stream_status(True)
                    continue
                item = (idx, frame)
                idx += 1
                if self.drop_old:
                    try:
                        self.out_queue.put_nowait(item)
                    except queue.Full:
                        # 丢最旧帧，保持实时性
                        try:
                            self.out_queue.get_nowait()
                        except queue.Empty:
                            pass
                        try:
                            self.out_queue.put_nowait(item)
                        except queue.Full:
                            pass
                else:
                    self.out_queue.put(item)  # 本地文件：背压不丢帧
        finally:
            self.capture.release()


class FallAlertService:
    """实时跌倒检测与告警服务。

    对外只暴露 run() 一个主入口：持续读取视频源，逐帧做 YOLO Pose + LSTM 滑窗
    推理，确认跌倒后回调 on_alert（若未提供则打印并保存事件）。
    """

    def __init__(
        self,
        pose_model: str | Path = DEFAULT_POSE_MODEL,
        lstm_model: str | Path = DEFAULT_LSTM_MODEL,
        on_alert: Callable[[FallAlert], None] | None = None,
        event_dir: str | Path = DEFAULT_EVENT_DIR,
        device: str = "auto",
        yolo_device: str | None = None,
        config: AlertConfig | None = None,
        on_env_report: Callable[[dict[str, Any]], None] | None = None,
        object_model: str | Path | None = DEFAULT_OBJECT_MODEL,
        env_thresholds: EnvironmentThresholds | None = None,
        home_thresholds: HomeSafetyThresholds | None = None,
        on_precursor: Callable[[PrecursorResult], None] | None = None,
        precursor_config: PrecursorConfig | None = None,
        danger_zones: list[tuple[float, float, float, float]] | None = None,
        precursor_model: str | Path | None = DEFAULT_PRECURSOR_MODEL,
        precursor_sample_dir: str | Path | None = DEFAULT_PRECURSOR_SAMPLE_DIR,
        on_finetune_ready: Callable[[int], None] | None = None,
        behavior_config: BehaviorConfig | None = None,
        on_behavior_report: Callable[[dict[str, Any]], None] | None = None,
        personalization_dir: str | Path | None = DEFAULT_PERSONALIZATION_DIR,
        personalization_config: PersonalizationConfig | None = None,
        on_personalized: Callable[[dict[str, Any]], None] | None = None,
        mental_assessor: Any | None = None,
        mental_visual_assessor: Any | None = None,
        mental_feature_provider: Callable[[], np.ndarray | None] | None = None,
        on_mental_report: Callable[[dict[str, Any]], None] | None = None,
        mental_openface_exe: str | Path | None = None,
        on_dri_report: Callable[[dict[str, Any]], None] | None = None,
        dri_sensors: dict[str, bool] | None = None,
        report_dir: str | Path | None = None,
        on_fall_risk_report: Callable[[dict[str, Any]], None] | None = None,
        fall_risk_config: FallRiskConfig | None = None,
    ) -> None:
        self.pose_model = Path(pose_model)
        self.lstm_model = Path(lstm_model)
        self.on_alert = on_alert
        self.event_dir = Path(event_dir)
        self.device = self._choose_device(device)
        self.yolo_device = yolo_device
        self.config = config or AlertConfig()
        self.on_env_report = on_env_report
        self.object_model_path = Path(object_model) if object_model else None
        self.env_thresholds = env_thresholds or EnvironmentThresholds()
        self.home_thresholds = home_thresholds or HomeSafetyThresholds()
        self._object_model: YOLO | None = None
        self.on_precursor = on_precursor
        self.precursor_config = precursor_config or PrecursorConfig()
        self.danger_zones = danger_zones or []
        self.precursor_model_path = Path(precursor_model) if precursor_model else None
        self.precursor_sample_dir = Path(precursor_sample_dir) if precursor_sample_dir else None
        self.on_finetune_ready = on_finetune_ready
        self.behavior_config = behavior_config or BehaviorConfig(data_dir=DEFAULT_BEHAVIOR_DIR)
        self.on_behavior_report = on_behavior_report
        self.on_personalized = on_personalized
        self.personalization_dir = Path(personalization_dir) if personalization_dir else None
        self.personalization_config = personalization_config
        # 心理模块：assessor 由外部提供（MentalRiskAssessor 实例，避免本模块强依赖），
        # 特征源可插拔（返回 (T, D) 特征数组或 None），低频触发 on_mental_report。
        self.mental_assessor = mental_assessor
        self.mental_visual_assessor = mental_visual_assessor
        self.mental_feature_provider = mental_feature_provider
        self.on_mental_report = on_mental_report
        self.mental_openface_exe = Path(mental_openface_exe) if mental_openface_exe else None
        self._last_mental_score: float | None = None  # 最近一次心理评分，供 DRI I_flat/R_neg 使用
        self._last_f0_std: float | None = None  # 最近一次 F0_std（Hz），供 DRI F0_std 维度使用
        self._mental_lock = threading.Lock()  # 心理评估串行化（模型实例非线程安全）
        self._dri: Any | None = None  # run() 内创建的 DRIModule，供 _mental_worker 记录采样
        self._speech_seconds_today: float = 0.0  # 当天累计说话秒数（言语互动量维度，日报告换算分钟）
        self._speech_day: str | None = None  # 言语互动量当前日期，跨天重置
        # 报告统一落盘（data/reports/*.jsonl），供报告前端读取；None 表示不落盘
        self.report_dir = Path(report_dir) if report_dir else None
        self._report_store: ReportStore | None = None
        # 环境检测手动触发标志文件：App 调触发接口写入，主循环消费后采样一次环境报告
        self._env_trigger_path = self.report_dir / "_env_trigger.flag" if self.report_dir else None
        self.on_dri_report = on_dri_report
        self.dri_sensors = dri_sensors
        self.on_fall_risk_report = on_fall_risk_report
        self.fall_risk_config = fall_risk_config or FallRiskConfig()
        self._recent_fall_count = 0  # 本次运行累计跌倒次数（供跌倒预测的近期跌倒史修正）
        self._last_dri_score: float | None = None  # 最近一次 DRI 日评估分数（供跌倒预测融合）

        if not self.pose_model.exists():
            raise FileNotFoundError(f"YOLO Pose model not found: {self.pose_model}")
        if not self.lstm_model.exists():
            raise FileNotFoundError(f"LSTM model not found: {self.lstm_model}")

    @staticmethod
    def _choose_device(requested: str) -> torch.device:
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(requested)

    def _load_lstm(self, model_path: str | Path | None = None) -> tuple[FallLSTM, np.ndarray, np.ndarray]:
        model_path = Path(model_path) if model_path else self.lstm_model
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        summary = checkpoint.get("summary", {})
        model_config = summary.get("model", {})
        model = FallLSTM(
            input_size=int(model_config.get("input_size", len(LSTM_FEATURE_COLUMNS))),
            hidden_size=int(model_config.get("hidden_size", 96)),
            num_layers=int(model_config.get("num_layers", 2)),
            dropout=float(model_config.get("dropout", 0.25)),
        ).to(self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        mean = np.asarray(checkpoint.get("feature_mean"), dtype=np.float32)
        std = np.asarray(checkpoint.get("feature_std"), dtype=np.float32)
        if mean.shape[0] != len(LSTM_FEATURE_COLUMNS) or std.shape[0] != len(LSTM_FEATURE_COLUMNS):
            mean = np.load(model_path.parent / "feature_mean.npy").astype(np.float32)
            std = np.load(model_path.parent / "feature_std.npy").astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return model, mean, std

    def _interpolate_window(
        self, rows: list[dict[str, Any]], end_time: float
    ) -> tuple[np.ndarray, float]:
        start_time = max(0.0, end_time - self.config.window_sec)
        df = pd.DataFrame(rows)
        window = df[(df["timestamp_sec"] >= start_time) & (df["timestamp_sec"] <= end_time)].copy()
        if len(window) < 2:
            raise ValueError("not enough frames in prediction window")

        missing = [column for column in LSTM_FEATURE_COLUMNS if column not in window.columns]
        if missing:
            raise ValueError(f"missing feature columns: {missing[:5]}")

        window = window.sort_values("timestamp_sec")
        detected_ratio = float(window["person_detected"].astype(bool).mean()) if "person_detected" in window else 0.0
        times = window["timestamp_sec"].astype(float).to_numpy()
        values = window[LSTM_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
        values = values.interpolate(limit_direction="both").fillna(0.0).to_numpy(dtype=np.float32)

        target_times = np.linspace(start_time, end_time, self.config.time_steps)
        output = np.empty((self.config.time_steps, len(LSTM_FEATURE_COLUMNS)), dtype=np.float32)
        for column_index in range(values.shape[1]):
            output[:, column_index] = np.interp(target_times, times, values[:, column_index]).astype(np.float32)
        return output, detected_ratio

    @torch.no_grad()
    def _predict_window(
        self, model: FallLSTM, sample: np.ndarray, mean: np.ndarray, std: np.ndarray
    ) -> float:
        scaled = ((sample - mean) / std).astype(np.float32)
        tensor = torch.from_numpy(scaled[None, :, :]).to(self.device)
        # FP16 模型（CUDA 加速）时输入同步转 half，否则 dtype 不匹配
        if next(model.parameters()).dtype == torch.float16:
            tensor = tensor.half()
        logit = model(tensor)
        return float(torch.sigmoid(logit).item())

    def _start_event_clip(
        self,
        frame: np.ndarray,
        clip_frames: Sequence[np.ndarray],
        fps: float,
        confidence: float,
        person_id: int | None,
    ) -> tuple[FallAlert, _PendingAlertClip]:
        self.event_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        event_id = f"fall-{stamp}-person-{person_id or 0}"
        snapshot = self.event_dir / f"{event_id}.jpg"
        clip = self.event_dir / f"{event_id}.mp4"
        cv2.imwrite(str(snapshot), frame)
        post_frames = max(1, int(fps * self.config.post_alert_clip_seconds))
        alert = FallAlert(
            event_id=event_id,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            timestamp_sec=0.0,
            confidence=confidence,
            segment_start_sec=0.0,
            segment_end_sec=0.0,
            snapshot=snapshot,
            clip=clip,
            person_id=person_id,
            clip_status="recording",
            pre_clip_seconds=self.config.clip_seconds,
            post_clip_seconds=self.config.post_alert_clip_seconds,
        )
        pending = _PendingAlertClip(
            event_id=event_id,
            person_id=person_id,
            clip_path=clip,
            fps=fps,
            frames=list(clip_frames),
            remaining_frames=post_frames,
            started_at=alert.timestamp,
            confidence=confidence,
            snapshot=snapshot,
        )
        return alert, pending

    def _finish_event_clip(self, pending: _PendingAlertClip) -> None:
        clip_path = self._write_clip(pending.clip_path, pending.frames, pending.fps)
        status = "completed" if clip_path is not None else "failed"
        self._write_event_log(pending.event_id, pending.confidence, pending.snapshot, clip_path)
        report = {
            "event_id": pending.event_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "person_id": pending.person_id,
            "confidence": pending.confidence,
            "snapshot": str(pending.snapshot) if pending.snapshot else None,
            "clip": str(clip_path) if clip_path else None,
            "clip_status": status,
        }
        self._record_report("alert_video", report)
        self._record_report("timeline", {
            "event_id": f"tl_{pending.event_id}_video",
            "timestamp": report["timestamp"],
            "event_type": "fall_video_ready",
            "title": "摔倒回看视频已生成",
            "description": "完整摔倒回看视频已保存，可供家属查看。",
            "severity": "critical",
            "person_id": pending.person_id,
            "snapshot": str(pending.snapshot) if pending.snapshot else None,
            "clip": str(clip_path) if clip_path else None,
            "metadata": {
                "fall_event_id": pending.event_id,
                "clip_status": status,
            },
        })
        print(f"[ALERT] 完整摔倒视频{('已保存：' + str(clip_path)) if clip_path else '保存失败'}")

    def _write_clip(self, clip: Path, frames: Sequence[np.ndarray], fps: float) -> Path | None:
        if not frames:
            return None
        height, width = frames[0].shape[:2]
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), max(fps, 1.0), (width, height))
        if not writer.isOpened():
            return None
        for frame in frames:
            writer.write(frame)
        writer.release()
        return clip

    def _write_event_log(
        self,
        event_id: str,
        confidence: float,
        snapshot: Path | None,
        clip: Path | None,
    ) -> None:
        log_path = self.event_dir / "fall_events.csv"
        write_header = not log_path.exists()
        with log_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if write_header:
                writer.writerow(["event_id", "timestamp", "confidence", "snapshot", "clip"])
            writer.writerow(
                [
                    event_id,
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    f"{confidence:.3f}",
                    str(snapshot) if snapshot else "",
                    str(clip) if clip else "",
                ]
            )

    def _load_object_model(self) -> YOLO | None:
        if not self._env_report_enabled():
            return None
        if self.object_model_path is None or not self.object_model_path.exists():
            return None
        return YOLO(str(self.object_model_path))

    def _env_report_enabled(self) -> bool:
        """环境报告有回调或有 report_dir 落盘时都应启用。"""
        return self.on_env_report is not None or self.report_dir is not None

    def _build_env_report(self, samples: list[tuple[np.ndarray, dict[str, Any], Any]]) -> dict[str, Any]:
        env_frames = []
        home_frames = []
        for frame, pose_row, objects in samples:
            timestamp_sec = float(pose_row.get("timestamp_sec", 0.0))
            env_frames.append(analyze_environment_frame(frame, pose_row, 0, timestamp_sec))
            if objects is not None:
                home_frames.append(
                    analyze_home_safety_frame(frame, pose_row, 0, timestamp_sec, self.home_thresholds, objects)
                )
        report: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "quality": summarize_environment(env_frames, self.env_thresholds),
        }
        if home_frames:
            report["home_safety"] = summarize_home_safety(home_frames, self.home_thresholds)
        return report

    def _record_report(self, kind: str, report: dict[str, Any]) -> None:
        """统一落盘一条报告（若启用 report_dir）。"""
        if self._report_store is not None:
            self._report_store.record(kind, report)

    def _record_device_event(self, online: bool) -> None:
        """视频流断流/恢复时，落盘一条 DEVICE（设备可用性）事件。"""
        report = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "online": online}
        self._record_report("device", enrich_device(report))
        state = "已恢复" if online else "离线"
        print(f"[DEVICE] 视频流{state}")

    def _mental_worker(self, frames: list[np.ndarray], media_path: str | Path | None = None) -> None:
        """后台线程：OpenFace 提取 + （可选）音频提取 + 心理评分 + 回调（不阻塞主循环的跌倒检测）。

        两路模型：media_path 为本地媒体文件时同时提取音频 MFCCs（A 路）+ F0_std；
        单路模型或 RTSP 流（media_path=None）只用视觉特征。
        心理任务串行化：模型实例非线程安全且 OpenFace 为单进程，已有任务在跑时跳过本次。
        """
        import tempfile

        import cv2

        lock = getattr(self, "_mental_lock", None)
        if lock is not None and not lock.acquire(blocking=False):
            print("[MENTAL] 上一次心理评估仍在进行，本次跳过")
            return
        try:
            ext = getattr(self, "_mental_openface_extractor", None)
            if ext is None or self.mental_assessor is None:
                return

            # 1) 视觉特征（OpenFace 709 维）
            with tempfile.TemporaryDirectory(prefix="of_mental_") as td:
                for i, f in enumerate(frames):
                    cv2.imwrite(str(Path(td) / f"{i:05d}.jpg"), f)
                visual = ext.extract_images(td)
            if visual is None or len(visual) == 0:
                print("[MENTAL] 缓冲帧未检测到人脸，本次跳过")
                return

            # 2) 音频特征（可选）：MFCCs 64 维（A 路）+ F0_std（DRI 维度）
            mfccs: np.ndarray | None = None
            f0_std: float | None = None
            if self.config.mental_audio_enabled and media_path is not None:
                try:
                    from audio_extractor import AudioExtractor

                    # RTSP 实时流无固定终点，拉取 30 秒音频分析；本地文件全量
                    is_stream = str(media_path).lower().startswith(LIVE_STREAM_PREFIXES)
                    duration = 30.0 if is_stream else None
                    audio_extractor = AudioExtractor()
                    audio = audio_extractor.analyze_media(media_path, duration=duration)
                    if audio is not None:
                        mfccs = audio["mfccs"]
                        f0_std = audio["f0_std"]
                        self._last_f0_std = f0_std
                        print(f"[MENTAL] 音频特征: MFCCs {mfccs.shape} F0_std={f0_std}")
                    elif audio_extractor.last_ffmpeg_stderr:
                        err_tail = "\n".join(audio_extractor.last_ffmpeg_stderr.strip().splitlines()[-5:])
                        print(f"[MENTAL] 音频提取失败（仅用视觉），ffmpeg 输出:\n{err_tail}")
                except Exception as exc:  # noqa: BLE001
                    print(f"[MENTAL] 音频提取失败（仅用视觉）: {exc}")

            # 3) 评分：两路（音频+视觉）或单路（视觉）
            if mfccs is not None:
                result = self.mental_assessor.predict_dual(mfccs, visual)
            elif self.mental_visual_assessor is not None:
                result = self.mental_visual_assessor.predict(visual)
            else:
                result = self.mental_assessor.predict(visual)
            self._last_mental_score = result.get("score")
            report: dict[str, Any] = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "label": result.get("label"),
                "label_text": result.get("label_text"),
                "score": result.get("score"),
                "audio_used": mfccs is not None,
                "f0_std": f0_std,
            }
            # 记录到 DRI 当日采样（心理/音频维度，日报告时取当天最坏值）
            if self._dri is not None:
                self._dri.record_sample({
                    "I_flat": result.get("score"),
                    "R_neg": result.get("score"),
                    "F0_std": f0_std,
                })
            self._record_report("mental", enrich_psychological(report))
            if self.on_mental_report is not None:
                self.on_mental_report(report)
            else:
                print(f"[MENTAL] {report['label_text']} 异常风险分={report['score']:.3f}"
                      f"{'（两路）' if mfccs is not None else '（仅视觉）'}")
        except Exception as exc:  # noqa: BLE001
            print(f"[MENTAL] 心理评估失败: {exc}")
        finally:
            if lock is not None:
                lock.release()

    def _speech_interaction_worker(self, media_source: str, stop_event: threading.Event) -> None:
        """后台线程：周期性 ffmpeg 拆音轨 + VAD 语音占比，累积当天说话分钟数。

        言语互动量（DRI speech_interaction，min/day）是独立维度，不依赖心理模块，
        即使 --no-mental 也照常采样。每次拉 speech_sample_duration 秒音频，用语音活动
        占比（extract_voice_ratio）外推到整个采样间隔，累加到当天总量；日报告时换算成
        分钟喂给 DRI。仅对可拆音轨的媒体源（本地文件 / RTSP / RTMP）生效，摄像头索引无音轨。
        """
        try:
            from audio_extractor import AudioExtractor
        except Exception as exc:  # noqa: BLE001
            print(f"[SPEECH] 言语互动量采样不可用，已跳过: {exc}")
            return

        extractor = AudioExtractor()
        while not stop_event.is_set():
            try:
                audio = extractor.analyze_media(
                    media_source, duration=self.config.speech_sample_duration
                )
                if audio is not None and audio.get("voice_ratio") is not None:
                    vr = float(audio["voice_ratio"])
                    today = time.strftime("%Y-%m-%d")
                    if self._speech_day != today:
                        self._speech_day = today
                        self._speech_seconds_today = 0.0
                    self._speech_seconds_today += vr * self.config.speech_sample_interval_seconds
                    print(
                        f"[SPEECH] 语音占比={vr:.2f} 当日累计说话≈{self._speech_seconds_today / 60.0:.1f}min"
                    )
                else:
                    print("[SPEECH] 本次音频无语音信号或提取失败，跳过")
            except Exception as exc:  # noqa: BLE001
                print(f"[SPEECH] 言语互动采样失败: {exc}")
            stop_event.wait(self.config.speech_sample_interval_seconds)

    def run(self, source: str | int, max_frames: int = 0, audio_source: str | Path | None = None) -> None:
        """持续运行跌倒检测直到视频流结束。

        Args:
            source: 视频文件路径、摄像头索引（如 0），或 OpenCV 可读的流地址
                （如 rtsp://...）。由调用方负责提供可用的取流地址。
            max_frames: 最多处理的帧数，0 表示不限制。用于调试和冒烟测试。
            audio_source: 独立音频流或音频文件；未提供时尝试使用 source 自带音轨。
        """
        lstm_model, mean, std = self._load_lstm()
        pose_model = YOLO(str(self.pose_model))
        object_model = self._load_object_model()
        # FP16 半精度：仅 CUDA 下启用（CPU 不支持 half 推理），效果无损。
        # LSTM 按 self.device 判断；YOLO 按 yolo_device（可能与 LSTM 不同设备）
        use_half = self.config.use_half and self.device.type == "cuda"
        yolo_cuda = (
            str(self.yolo_device).startswith("cuda")
            if self.yolo_device is not None
            else self.device.type == "cuda"
        )
        yolo_use_half = self.config.use_half and yolo_cuda
        if use_half:
            lstm_model = lstm_model.half()
            print("[OPT] FP16 半精度已启用（LSTM / CUDA）")
        if yolo_use_half:
            pose_model = pose_model.half()
            if object_model is not None:
                object_model.half()
            print("[OPT] FP16 半精度已启用（YOLO / CUDA）")

        # 多人监护：每位被跟踪者一套独立状态（窗口/状态机/前兆/收集器），
        # 数据按人隔离。track_id 为 None 时退化为单人模式（key=0）。
        precursor_zones_ready = bool(self.danger_zones)

        # 前兆学习模型：默认 off（前兆预警已摘除，只保留步频信号供行为监测）。
        # 如需恢复，precursor_mode 设为 auto/model/rule/hybrid。
        precursor_mode = self.config.precursor_mode
        precursor_lstm: FallLSTM | None = None
        precursor_mean: np.ndarray | None = None
        precursor_std: np.ndarray | None = None
        precursor_enabled = precursor_mode != "off"
        if precursor_enabled:
            if precursor_mode != "rule" and self.precursor_model_path is not None and self.precursor_model_path.exists():
                precursor_lstm, precursor_mean, precursor_std = self._load_lstm(self.precursor_model_path)
                if use_half:
                    precursor_lstm = precursor_lstm.half()
                print(f"Loaded precursor LSTM model: {self.precursor_model_path}")
                if precursor_mode == "auto":
                    precursor_mode = "hybrid"
            elif precursor_mode == "auto":
                precursor_mode = "rule"
            if precursor_mode in ("model", "hybrid") and precursor_lstm is None:
                precursor_mode = "rule"
        print(f"Precursor mode: {precursor_mode}")

        # 行为监测：5 分钟聚合 + 日报告 + 风险评分（房间级，多人合并）
        behavior_monitor: BehaviorMonitor | None = None
        dri: DRIModule | None = None
        if self.behavior_config is not None:
            bcfg = self.behavior_config
            # DRI V2（DRI_B）：纵向行为偏离风险，与视听心理模型分层。
            # 传感器自适应：客厅摄像头 + 步态 + 音频（言语互动）+ 活动节律 + 光照节律。
            # 外出频次改用客厅摄像头「离开画面」判断（同 living_room）；睡眠碎片化仍需卧室传感器。
            dri = DRIModule(
                person_id="elder_001",
                available_sensors={
                    "living_room": True,
                    "gait": True,
                    "interaction_audio": True,
                    "activity_24h": True,
                    "light": True,
                },
                baseline_min_days=max(1, int(getattr(bcfg, "min_baseline_days", 7))),
            )
            self._dri = dri
            print(f"[DRI] {dri.describe()}")

            # 包装 on_report：行为日报告出来后，同步算一次 DRI 并回调
            outer_report = bcfg.on_report if bcfg.on_report is not None else self.on_behavior_report

            def _behavior_report_wrapper(report: dict[str, Any]) -> None:
                if dri is not None and behavior_monitor is not None:
                    features = behavior_monitor.get_daily_features()
                    # 光照节律：从按小时亮度采样算昼夜节律异常度（夜间越亮/昼夜不分 → 越异常）
                    day_vals = [
                        hourly_brightness_sum[h] / hourly_brightness_n[h]
                        for h in range(8, 20) if hourly_brightness_n[h] > 0
                    ]
                    night_vals = [
                        hourly_brightness_sum[h] / hourly_brightness_n[h]
                        for h in list(range(20, 24)) + list(range(0, 8))
                        if hourly_brightness_n[h] > 0
                    ]
                    if day_vals and night_vals:
                        day_b = sum(day_vals) / len(day_vals)
                        night_b = sum(night_vals) / len(night_vals)
                        contrast = max(0.0, day_b - night_b)  # 昼夜对比度（越大越正常）
                        features["light_rhythm_abnormal"] = round(1.0 - contrast / 255.0, 4)
                    # 言语互动量：当天累计说话分钟数（min/day）
                    if self._speech_seconds_today > 0:
                        features["speech_interaction"] = round(self._speech_seconds_today / 60.0, 2)
                    # V2：日汇总特征传入；update_baseline=True 用于积累个人纵向基线
                    dri_report = dri.evaluate_daily(features, update_baseline=True)
                    self._last_dri_score = dri_report.get("dri_score")
                    self._record_report("behavior", enrich_behavior(report))
                    self._record_report("dri", dri_report)
                    if self.on_dri_report is not None:
                        self.on_dri_report(dri_report)
                    else:
                        trend = dri_report.get("trend", {})
                        trend_txt = f" | {trend['trend_text']}" if trend.get("available") else ""
                        print(
                            f"[DRI] 等级{dri_report['level']} 分={dri_report['dri_score']} "
                            f"({dri_report['active_dimensions']}/{dri_report['total_dimensions']}维) "
                            f"{dri_report['care_text']}{trend_txt}"
                        )
                if outer_report is not None:
                    outer_report(report)

            bcfg.on_report = _behavior_report_wrapper
            behavior_monitor = BehaviorMonitor(bcfg)
            print(f"[BEHAVIOR] 行为监测已开启: {bcfg.data_dir} (聚合{bcfg.aggregate_seconds:.0f}s)")

        # 心理模块：低频评估（可插拔特征源）
        #  - 外部传入 mental_feature_provider：同步调用（原逻辑）
        #  - 否则内置 OpenFace 特征源：主循环攒帧，触发时后台线程提取+评分，不阻塞跌倒检测
        mental_openface: Any | None = None
        mental_frame_buffer: list[np.ndarray] = []
        if self.mental_assessor is not None:
            if self.config.mental_enabled and self.mental_feature_provider is None:
                try:
                    from openface_extractor import OpenFaceExtractor

                    if self.mental_openface_exe is not None:
                        mental_openface = OpenFaceExtractor(exe_path=self.mental_openface_exe)
                    else:
                        mental_openface = OpenFaceExtractor()
                    self._mental_openface_extractor = mental_openface
                    print(
                        f"[MENTAL] 心理模块已挂载（内置 OpenFace 特征源, 触发间隔 "
                        f"{self.config.mental_check_interval_seconds:.0f}s, 每次 {self.config.mental_face_frames} 帧）"
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"[MENTAL] OpenFace 特征源初始化失败，心理模块停用: {exc}")
                    self.mental_assessor = None
            elif self.mental_feature_provider is not None:
                print(
                    f"[MENTAL] 心理模块已挂载（外部特征源, 触发间隔 "
                    f"{self.config.mental_check_interval_seconds:.0f}s）"
                )
            else:
                print("[MENTAL] 心理模块已挂载，但未启用（mental_enabled=False 且无外部特征源）")

        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open source: {source}")
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        fps = float(source_fps if source_fps and source_fps > 1 else self.config.fallback_fps)
        max_rows = max(2, int(self.config.window_sec * fps / max(self.config.frame_step, 1)) + 5)
        clip_maxlen = max(1, int(fps * self.config.clip_seconds))

        print(f"Loaded LSTM model: {self.lstm_model}")
        print(f"Device: {self.device}")

        # 报告统一落盘
        if self.report_dir is not None:
            self._report_store = ReportStore(self.report_dir)
            print(f"[REPORT] 报告落盘已启用: {self.report_dir}")

        # 按人状态字典：track_id -> _PersonState。key=0 为无跟踪时的单人物。
        persons: dict[int, _PersonState] = {}

        def ensure_person(track_id: int | None) -> _PersonState:
            key = track_id if track_id is not None else 0
            state = persons.get(key)
            if state is not None:
                return state
            state = _PersonState(key, self.config, self.precursor_config, self.danger_zones)
            state.recent_rows = deque(maxlen=max_rows)
            state.clip_frames = deque(maxlen=clip_maxlen)
            # 按人创建跌倒预测器（复用同一条 pose 序列，每人独立步态基线）
            if self.config.fall_risk_enabled:
                fr_base = Path(self.config.fall_risk_baseline_dir)
                fr_sub = fr_base if key == 0 else fr_base / f"person_{key}"
                fr_cfg = replace(self.fall_risk_config, baseline_path=fr_sub / "baseline.json")
                state.fall_risk = FallRiskPredictor(config=fr_cfg)
            # 按人创建前兆微调收集器（key=0 保持原路径兼容单人）
            if self.config.finetune_sample_enabled and self.precursor_sample_dir is not None and precursor_lstm is not None:
                base = self.precursor_sample_dir if key == 0 else self.precursor_sample_dir / f"person_{key}"
                state.sample_collector = PrecursorSampleCollector(
                    base, target_samples=self.config.finetune_sample_target
                )
                print(
                    f"[FINETUNE] 人{key} 正常窗口收集已开启: {base} "
                    f"(已有 {state.sample_collector.count}/{self.config.finetune_sample_target})"
                )
            # 按人创建个性化收集器 + 加载该人已有基线（个性化服务于前兆阈值校准，前兆关闭时一并停用）
            if precursor_enabled and self.personalization_dir is not None:
                base = self.personalization_dir if key == 0 else self.personalization_dir / f"person_{key}"
                pconfig = PersonalizationConfig(sample_dir=base)
                if self.personalization_config is not None:
                    pconfig = PersonalizationConfig(
                        sample_dir=base,
                        target_samples=self.personalization_config.target_samples,
                        low_risk_threshold=self.personalization_config.low_risk_threshold,
                        std_multiplier=self.personalization_config.std_multiplier,
                    )
                state.collector = SampleCollector(pconfig)
                if state.collector.baseline_exists():
                    baseline = json.loads(state.collector.baseline_path.read_text(encoding="utf-8"))
                    if baseline:
                        new_cfg = calibrate_config(baseline, PrecursorConfig(), pconfig.std_multiplier)
                        state.precursor.config = new_cfg
                        print(
                            f"[PERSONALIZATION] 人{key} 已加载个人基线，前兆阈值已校准 "
                            f"(tilt_rate>{new_cfg.tilt_rate_threshold:.1f})"
                        )
            persons[key] = state
            return state

        # 取流/推理异步：实时流（RTSP/HTTP/摄像头）用 reader 线程并行读帧，
        # 本地文件读取快，直接串行更快（避免无谓线程开销）
        reader: _FrameReader | None = None
        stop_event = threading.Event()
        frame_queue: queue.Queue | None = None
        # 言语互动量：独立音频采样线程（ffmpeg 拆音轨 + VAD），不依赖心理模块
        if self.config.speech_interaction_enabled and self._dri is not None:
            media_source = str(audio_source or source) if isinstance(audio_source or source, (str, Path)) else None
            if media_source is not None:
                threading.Thread(
                    target=self._speech_interaction_worker,
                    args=(media_source, stop_event),
                    daemon=True,
                ).start()
                print("[SPEECH] 言语互动量采样已开启（DRI speech_interaction 维度）")
        is_live = isinstance(source, int) or (
            not isinstance(source, int) and str(source).lower().startswith(LIVE_STREAM_PREFIXES)
        )
        if self.config.async_reading and is_live:
            frame_queue = queue.Queue(maxsize=4)
            reader = _FrameReader(capture, source, frame_queue, stop_event, drop_old=True, on_stream_status=self._record_device_event)
            reader.start()
            print("[OPT] 取流/推理异步已启用（实时流 reader 线程，丢旧帧保持实时）")

        seen = 0
        processed = 0
        env_collecting = False
        env_buffer: list[tuple[np.ndarray, dict[str, Any], Any]] = []
        last_mental_at: float | None = None
        mental_status_shown = False  # 无特征源时只提示一次
        prev_gray: np.ndarray | None = None
        baseline_gray: np.ndarray | None = None
        # 光照节律：按墙钟小时采样画面亮度（日报告时算 light_rhythm_abnormal）
        hourly_brightness_sum = [0.0] * 24
        hourly_brightness_n = [0] * 24
        unstable_frames = 0
        stable_frames = 0
        last_person_detected = False  # 上一推理帧是否检测到人（用于静止降频）
        static_skip_count = 0  # 静止无人时连续跳过的帧数
        pending_alert_clips: list[_PendingAlertClip] = []
        try:
            while True:
                if reader is not None and frame_queue is not None:
                    item = frame_queue.get()
                    if item is None:
                        break
                    frame_index, frame = item
                    seen = frame_index
                    if seen % self.config.frame_step != 0:
                        continue
                else:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if seen % self.config.frame_step != 0:
                        seen += 1
                        continue

                # ---- 画面静止闸门：云台转动时跳过姿态分析 ----
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # 光照节律采样：按墙钟小时累积画面亮度
                _hr = time.localtime().tm_hour
                hourly_brightness_sum[_hr] += float(gray.mean())
                hourly_brightness_n[_hr] += 1
                if prev_gray is None:
                    prev_gray = gray
                    baseline_gray = gray.copy()
                if self.config.motion_gate_enabled:
                    motion_score = compute_motion_score(gray, prev_gray)
                    prev_gray = gray
                    if not is_stable(motion_score, self.config.motion_threshold):
                        unstable_frames += 1
                        stable_frames = 0
                        if unstable_frames == 1:
                            print("[GATE] 画面在动（云台转动？），暂停姿态分析")
                        seen += 1
                        continue
                    stable_frames += 1
                    if unstable_frames > 0 and stable_frames >= self.config.stable_grace_frames:
                        # 刚恢复稳定：检查场景是否大变（转到新方向），大变则重新检测危险区域
                        if is_scene_changed(
                            scene_similarity(gray, baseline_gray), self.config.scene_change_threshold
                        ):
                            print("[GATE] 检测到场景大变，重新检测危险区域")
                            precursor_zones_ready = False
                            baseline_gray = gray.copy()
                        unstable_frames = 0
                else:
                    prev_gray = gray

                # ---- 静止降频（无损）：画面静止 + 上一帧无人 + 不在环境采样 → 隔 N 帧推理一次
                if (
                    self.config.static_interval > 0
                    and not env_collecting
                    and not last_person_detected
                    and static_skip_count < self.config.static_interval
                ):
                    static_skip_count += 1
                    # 补记「无人行」进所有已跟踪人的窗口，保证 LSTM 窗口时间覆盖连续
                    row_skip = build_row(seen, fps, frame.shape, None, None, None, self.config.keypoint_conf)
                    for st in persons.values():
                        st.recent_rows.append(row_skip)
                    seen += 1
                    # 行为监测补记「无人」时长，不丢行为统计
                    if behavior_monitor is not None:
                        behavior_monitor.update(
                            {"person_detected": False, "center_x": 0.5, "center_y": 0.5,
                             "cadence": 0.0, "is_active": False},
                            seen / fps,
                        )
                    continue
                static_skip_count = 0

                # 前兆危险区域：未标注时用 yolo26s 自动检测一次（固定场景，家具不变），
                # 同步给所有已跟踪的人（多人共用同一套房间危险区域）
                if not precursor_zones_ready and object_model is not None:
                    zones = detect_danger_zones(frame, object_model)
                    self.danger_zones = zones
                    for st in persons.values():
                        st.precursor.danger_zones = zones
                    precursor_zones_ready = True
                    if zones:
                        print(f"[PRECURSOR] 自动检测到 {len(zones)} 个危险区域")

                predict_kwargs: dict[str, Any] = {"verbose": False, "conf": self.config.person_conf}
                if self.yolo_device is not None:
                    predict_kwargs["device"] = self.yolo_device
                # 多人跟踪：model.track 给画面中每个人分配稳定 track_id
                result = pose_model.track(frame, persist=True, **predict_kwargs)[0]
                person_list = select_persons(result, self.config.person_conf)
                annotated = result.plot() if person_list else frame.copy()
                timestamp_sec = seen / fps

                if pending_alert_clips:
                    finished_clips: list[_PendingAlertClip] = []
                    for pending in pending_alert_clips:
                        if pending.remaining_frames <= 0:
                            finished_clips.append(pending)
                            continue
                        pending.frames.append(annotated.copy())
                        pending.remaining_frames -= 1
                        if pending.remaining_frames <= 0:
                            finished_clips.append(pending)
                    for pending in finished_clips:
                        self._finish_event_clip(pending)
                        pending_alert_clips.remove(pending)

                main_row: dict[str, Any] | None = None
                main_precursor_result: PrecursorResult | None = None

                if person_list:
                    last_person_detected = True
                    for p in person_list:
                        tid = p["track_id"]
                        st = ensure_person(tid)
                        row = build_row(
                            seen, fps, frame.shape, p["box"], p["points"], p["confidence"], self.config.keypoint_conf
                        )
                        st.recent_rows.append(row)
                        st.latest_row = row
                        st.clip_frames.append(annotated.copy())

                        # 该人的跌倒 LSTM 窗口
                        probability: float | None = None
                        is_fall: bool | None = None
                        sample: np.ndarray | None = None
                        if timestamp_sec >= self.config.window_sec and len(st.recent_rows) >= 2:
                            try:
                                sample, detected_ratio = self._interpolate_window(list(st.recent_rows), timestamp_sec)
                            except ValueError:
                                # 窗口内帧不足（如刚经历云台转动/长时间无人），本次跳过预测即可，不崩溃
                                sample, detected_ratio = None, 0.0
                            if sample is not None and detected_ratio >= self.config.min_detected_ratio:
                                probability = self._predict_window(lstm_model, sample, mean, std)
                                is_fall = probability >= self.config.threshold

                        # 该人的前兆检测：规则版 + 模型通道（低阈值+连续确认）并行
                        precursor_result = st.precursor.update(row, timestamp_sec)
                        precursor_triggered = False
                        precursor_prob: float | None = None
                        if precursor_mode in ("model", "hybrid") and sample is not None and precursor_lstm is not None:
                            precursor_prob = self._predict_window(
                                precursor_lstm, sample, precursor_mean, precursor_std
                            )
                            if precursor_prob >= self.config.precursor_threshold:
                                st.precursor_confirm_count += 1
                            else:
                                st.precursor_confirm_count = 0
                            model_precursor = (
                                st.precursor_confirm_count >= self.config.precursor_confirm_frames
                                and (
                                    st.precursor_last_alert_at is None
                                    or (timestamp_sec - st.precursor_last_alert_at) >= self.config.precursor_cooldown_seconds
                                )
                            )
                            if model_precursor:
                                st.precursor_last_alert_at = timestamp_sec
                                precursor_result = PrecursorResult(
                                    risk_score=round(min(100.0, precursor_prob * 100.0), 1),
                                    is_precursor=True,
                                    signals={**precursor_result.signals, "model_probability": precursor_prob},
                                )
                                precursor_triggered = True
                        # 规则版兜底：rule 模式，或 hybrid 下模型未触发时
                        if not precursor_triggered and precursor_mode in ("rule", "hybrid") and precursor_result.is_precursor:
                            precursor_triggered = True
                        st.latest_precursor_result = precursor_result

                        # 该人的前兆微调数据收集（按人分目录）
                        if st.sample_collector is not None and sample is not None:
                            if (
                                (probability is None or probability < self.config.finetune_sample_max_prob)
                                and (precursor_prob is None or precursor_prob < self.config.finetune_sample_max_precursor_prob)
                                and precursor_result.risk_score < self.config.finetune_sample_max_risk
                                and (
                                    st.last_finetune_sample_at is None
                                    or (timestamp_sec - st.last_finetune_sample_at) >= self.config.window_sec
                                )
                            ):
                                enough = st.sample_collector.collect(sample, timestamp_sec)
                                st.last_finetune_sample_at = timestamp_sec
                                if enough:
                                    print(
                                        f"[FINETUNE] 人{tid or 0} 已攒够 {st.sample_collector.target_samples} 个正常窗口，"
                                        f"可运行 finetune_precursor.py 做个性化微调"
                                    )
                                    if self.on_finetune_ready is not None:
                                        self.on_finetune_ready(st.sample_collector.count)
                                    st.sample_collector.archive_and_reset()

                        # 该人的前兆告警（带人标识）
                        if precursor_triggered:
                            if self.on_precursor is not None:
                                self.on_precursor(precursor_result)
                            else:
                                print(f"[PRECURSOR] 人{tid or 0} 摔倒前兆预警 风险分={precursor_result.risk_score}")

                        # 该人的跌倒状态机 + 告警（带人标识）
                        if is_fall is not None:
                            should_alert, seg_start, seg_end, max_prob = st.state_machine.update(
                                timestamp_sec, is_fall, probability or 0.0
                            )
                            if should_alert and seg_start is not None and seg_end is not None:
                                alert, pending_clip = self._start_event_clip(
                                    annotated,
                                    list(st.clip_frames),
                                    fps,
                                    max_prob,
                                    tid,
                                )
                                alert.timestamp_sec = timestamp_sec
                                alert.segment_start_sec = seg_start
                                alert.segment_end_sec = seg_end
                                pending_alert_clips.append(pending_clip)
                                # V2 DRI 不做跌倒史修正（纯行为偏离）；跌倒史修正在 fall_risk_predictor 里保留
                                self._recent_fall_count += 1  # 跌倒预测的近期跌倒史修正计数
                                # 统一落盘（供报告前端）
                                from dataclasses import asdict

                                self._record_report("alert", enrich_alert(asdict(alert)))
                                if self.on_alert is not None:
                                    self.on_alert(alert)
                                else:
                                    print(
                                        f"[ALERT] 人{tid or 0} 疑似跌倒 {alert.segment_start_sec:.1f}s-"
                                        f"{alert.segment_end_sec:.1f}s，最高概率 {alert.confidence:.3f}"
                                    )
                                    if alert.snapshot is not None:
                                        print(f"[ALERT] 截图已保存：{alert.snapshot}")

                        # 该人的个性化：低风险帧信号收集 + 自动算基线并切换阈值（按人分目录）
                        if st.collector is not None:
                            enough = st.collector.collect(
                                precursor_result.signals, precursor_result.risk_score, timestamp_sec
                            )
                            if enough:
                                baseline = compute_baseline(st.collector.samples_path)
                                if baseline:
                                    new_cfg = calibrate_config(baseline, PrecursorConfig(), st.collector.config.std_multiplier)
                                    st.precursor.config = new_cfg
                                    st.collector.baseline_path.write_text(
                                        json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8"
                                    )
                                    print(
                                        f"[PERSONALIZATION] 人{tid or 0} 已算个人基线并切换个性化阈值 "
                                        f"(tilt_rate>{new_cfg.tilt_rate_threshold:.1f}, "
                                        f"jitter>{new_cfg.jitter_threshold:.3f})"
                                    )
                                    if self.on_personalized is not None:
                                        self.on_personalized(baseline)
                                    st.collector.archive_and_reset()  # 继续积累，持续更新

                        # 跌倒预测（步频/步态，60 秒窗口 + 个人基线；复用同一条 pose 序列，不额外推理）
                        if st.fall_risk is not None:
                            fr_report = st.fall_risk.update(
                                row,
                                timestamp_sec,
                                dri_score=self._last_dri_score,
                                recent_fall_events=self._recent_fall_count,
                            )
                            if fr_report is not None:
                                fr_report["person_id"] = tid
                                self._record_report("fall_risk", enrich_fall_risk(fr_report))
                                if self.on_fall_risk_report is not None:
                                    self.on_fall_risk_report(fr_report)
                                else:
                                    print(
                                        f"[FALL_RISK] 人{tid or 0} 跌倒风险 {fr_report['risk_level']} "
                                        f"分={fr_report['risk_score']} 基线={fr_report['baseline_status']}"
                                    )

                        # 记录主人物（第一个 = 面积最大），供行为/环境使用
                        if main_row is None:
                            main_row = row
                            main_precursor_result = precursor_result
                else:
                    # 无人：给所有已跟踪的人补「无人行」，保持 LSTM 窗口时间连续；行为监测记无人
                    last_person_detected = False
                    row_none = build_row(seen, fps, frame.shape, None, None, None, self.config.keypoint_conf)
                    main_row = row_none
                    for st in persons.values():
                        st.recent_rows.append(row_none)
                    if behavior_monitor is not None:
                        behavior_monitor.update(
                            {"person_detected": False, "center_x": 0.5, "center_y": 0.5,
                             "cadence": 0.0, "is_active": False},
                            timestamp_sec,
                        )

                # 行为监测（房间级，用主人物）：活跃/静止/位置/步频 + DRI 增维(躺卧/暗室)
                if behavior_monitor is not None and person_list and main_row is not None and main_precursor_result is not None:
                    fw = main_row.get("frame_width") or 1
                    fh = main_row.get("frame_height") or 1
                    pd_det = bool(main_row.get("person_detected", False))
                    bmeta = {
                        "person_detected": pd_det,
                        "center_x": (main_row.get("bbox_center_x") or 0.5) / fw if pd_det else 0.5,
                        "center_y": (main_row.get("bbox_center_y") or 0.5) / fh if pd_det else 0.5,
                        "cadence": main_precursor_result.signals.get("cadence", 0.0),
                        "is_active": main_precursor_result.signals.get("cadence", 0.0) > 0.5,
                        "lying": pd_det and float(main_row.get("bbox_width_height_ratio") or 0.0) > LIE_RATIO_THRESHOLD,
                        "is_dark": pd_det and float(gray.mean()) < DARK_BRIGHTNESS_THRESHOLD,
                    }
                    behavior_monitor.update(bmeta, timestamp_sec)

                # 环境检测手动触发：App 调触发接口写入标志文件，此处消费后连续采样
                # env_sample_frames 帧，汇总成一份报告回调给外部。不再定时自动检测。
                if self._env_report_enabled() and self._env_trigger_path is not None:
                    if not env_collecting:
                        if self._env_trigger_path.exists():
                            try:
                                self._env_trigger_path.unlink()
                            except OSError:
                                pass
                            env_collecting = True
                            env_buffer = []
                    if env_collecting:
                        objects = None
                        if object_model is not None:
                            object_kwargs: dict[str, Any] = {"verbose": False, "conf": self.config.env_object_conf}
                            if self.yolo_device is not None:
                                object_kwargs["device"] = self.yolo_device
                            object_result = object_model.predict(frame, **object_kwargs)[0]
                            objects = parse_yolo_objects(object_result, self.config.env_object_conf)
                        env_row = main_row if main_row is not None else build_row(
                            seen, fps, frame.shape, None, None, None, self.config.keypoint_conf
                        )
                        env_buffer.append((frame.copy(), env_row, objects))
                        if len(env_buffer) >= self.config.env_sample_frames:
                            report = self._build_env_report(env_buffer)
                            self._record_report("environment", enrich_environment(report))
                            if self.on_env_report is not None:
                                self.on_env_report(report)
                            env_collecting = False

                # 心理模块：帧缓冲（每 mental_face_sample_every 帧存 1 帧，供 OpenFace 特征源使用）
                if mental_openface is not None and (seen % self.config.mental_face_sample_every) == 0:
                    mental_frame_buffer.append(frame.copy())
                    if len(mental_frame_buffer) > self.config.mental_face_frames:
                        mental_frame_buffer.pop(0)

                # 心理模块低频评估：每隔 mental_check_interval_seconds 触发一次。
                # 特征源可插拔：外部 mental_feature_provider（同步）或内置 OpenFace（后台线程，不阻塞检测）。
                if self.mental_assessor is not None:
                    now_mental = time.monotonic()
                    if last_mental_at is None or (now_mental - last_mental_at) >= self.config.mental_check_interval_seconds:
                        last_mental_at = now_mental
                        feat: np.ndarray | None = None
                        if self.mental_feature_provider is not None:
                            try:
                                feat = self.mental_feature_provider()
                            except Exception as exc:  # noqa: BLE001
                                print(f"[MENTAL] 特征生成失败: {exc}")
                        if feat is not None:
                            try:
                                result = self.mental_assessor.predict(feat)
                                self._last_mental_score = result.get("score")
                                report = {
                                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    "label": result.get("label"),
                                    "label_text": result.get("label_text"),
                                    "score": result.get("score"),
                                }
                                if self.on_mental_report is not None:
                                    self.on_mental_report(report)
                                else:
                                    print(
                                        f"[MENTAL] {report['label_text']} 异常风险分={report['score']:.3f}"
                                    )
                            except Exception as exc:  # noqa: BLE001
                                print(f"[MENTAL] 心理评估失败: {exc}")
                        elif mental_openface is not None:
                            # 内置 OpenFace 特征源：后台线程异步提取+评分，主循环继续跌倒检测
                            if mental_frame_buffer:
                                # 本地媒体文件 / RTSP 流都可提取音频（两路）；摄像头索引(纯 int)只用视觉
                                media_path = (
                                    str(audio_source or source) if isinstance(audio_source or source, (str, Path))
                                    else None
                                )
                                threading.Thread(
                                    target=self._mental_worker,
                                    args=(list(mental_frame_buffer), media_path),
                                    daemon=True,
                                ).start()
                        elif not mental_status_shown:
                            mental_status_shown = True
                            print("[MENTAL] 心理模块已挂载，等待特征源。")

                seen += 1
                processed += 1
                if max_frames and processed >= max_frames:
                    break
        finally:
            for pending in list(pending_alert_clips):
                self._finish_event_clip(pending)
                pending_alert_clips.remove(pending)
            if dri is not None and behavior_monitor is not None and processed > 0:
                try:
                    features = behavior_monitor.get_daily_features()
                    day_vals = [
                        hourly_brightness_sum[h] / hourly_brightness_n[h]
                        for h in range(8, 20) if hourly_brightness_n[h] > 0
                    ]
                    night_vals = [
                        hourly_brightness_sum[h] / hourly_brightness_n[h]
                        for h in list(range(20, 24)) + list(range(0, 8))
                        if hourly_brightness_n[h] > 0
                    ]
                    if day_vals and night_vals:
                        day_b = sum(day_vals) / len(day_vals)
                        night_b = sum(night_vals) / len(night_vals)
                        features["light_rhythm_abnormal"] = round(1.0 - max(0.0, day_b - night_b) / 255.0, 4)
                    if self._speech_seconds_today > 0:
                        features["speech_interaction"] = round(self._speech_seconds_today / 60.0, 2)
                    dri_report = dri.evaluate_daily(features, update_baseline=True)
                    self._last_dri_score = dri_report.get("dri_score")
                    dri_report["snapshot_reason"] = "service_stop"
                    self._record_report("dri", dri_report)
                    print(
                        f"[DRI] Snapshot saved: score={dri_report.get('dri_score')} "
                        f"dimensions={dri_report.get('active_dimensions')}/{dri_report.get('total_dimensions')}"
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"[DRI] Snapshot failed: {exc}")
            for person_id, st in list(persons.items()):
                if st.fall_risk is None or not st.fall_risk.samples:
                    continue
                try:
                    metrics = compute_window_metrics(list(st.fall_risk.samples))
                    fr_report = st.fall_risk.evaluate_metrics(
                        metrics,
                        dri_score=self._last_dri_score,
                        recent_fall_events=self._recent_fall_count,
                    )
                    fr_report["person_id"] = person_id
                    fr_report["video_timestamp_sec"] = round(float(st.fall_risk.samples[-1].timestamp_sec), 3)
                    fr_report["window_start_sec"] = round(float(st.fall_risk.samples[0].timestamp_sec), 3)
                    fr_report["window_end_sec"] = round(float(st.fall_risk.samples[-1].timestamp_sec), 3)
                    fr_report["sample_count"] = len(st.fall_risk.samples)
                    fr_report["snapshot_reason"] = "service_stop"
                    self._record_report("fall_risk", enrich_fall_risk(fr_report))
                    print(
                        f"[FALL_RISK] Snapshot saved: person={person_id} "
                        f"score={fr_report.get('risk_score')} level={fr_report.get('risk_level')}"
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"[FALL_RISK] Snapshot failed for person={person_id}: {exc}")
            if reader is not None:
                stop_event.set()
                reader.join(timeout=3)
            else:
                capture.release()

        print(f"Processed frames: {processed}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run realtime fall detection service from a video or stream.")
    parser.add_argument("--source", required=True, help="Video path, camera index, or OpenCV-readable stream URL.")
    parser.add_argument("--pose-model", default=str(DEFAULT_POSE_MODEL))
    parser.add_argument("--lstm-model", default=str(DEFAULT_LSTM_MODEL))
    parser.add_argument("--precursor-model", default=str(DEFAULT_PRECURSOR_MODEL),
                        help="Precursor LSTM model (empty = rule mode).")
    parser.add_argument("--precursor-mode", default="off", choices=["off", "auto", "model", "rule", "hybrid"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--yolo-device", default=None)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--confirm-seconds", type=float, default=1.0)
    parser.add_argument("--cooldown-seconds", type=float, default=20.0)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames. 0 means no limit.")
    parser.add_argument("--half", action="store_true",
                        help="Enable FP16 half-precision (CUDA only). 实测本环境反而更慢，默认关闭。")
    parser.add_argument("--static-interval", type=int, default=5,
                        help="When scene is static & no person, infer every N frames (0=never skip).")
    parser.add_argument("--disable-motion-gate", action="store_true",
                        help="Disable PTZ motion gate. Use only for ablation tests.")
    parser.add_argument("--no-async", action="store_true", help="Disable async frame reading (reader thread).")
    parser.add_argument("--env-report", action="store_true", help="Enable periodic environment report.")
    parser.add_argument("--finetune-dir", default=str(DEFAULT_PRECURSOR_SAMPLE_DIR),
                        help="Dir for auto-collected normal windows (finetune data).")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    config = AlertConfig(
        threshold=args.threshold,
        confirm_seconds=args.confirm_seconds,
        cooldown_seconds=args.cooldown_seconds,
        frame_step=args.frame_step,
        precursor_mode=args.precursor_mode,
        use_half=args.half,
        async_reading=not args.no_async,
        static_interval=args.static_interval,
        motion_gate_enabled=not args.disable_motion_gate,
    )
    service = FallAlertService(
        pose_model=args.pose_model,
        lstm_model=args.lstm_model,
        precursor_model=args.precursor_model,
        device=args.device,
        yolo_device=args.yolo_device,
        config=config,
        on_env_report=(lambda report: print(f"[ENV] {report}")) if args.env_report else None,
        precursor_sample_dir=args.finetune_dir,
    )
    service.run(source=args.source, max_frames=args.max_frames)
