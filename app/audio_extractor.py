# -*- coding: utf-8 -*-
"""音频特征提取封装：视频/音频文件 -> MFCCs 64 维 + F0_std + 语速。

- MFCCs 64 维：与 MPDD 训练数据一致（librosa，n_mfcc=64, n_fft=2048, hop_length=512，
  extra_mfcc64.py 同款参数，统一重采样 16kHz），形状 (T, 64)，供心理模型 A 路输入。
- F0_std：基频标准差（Hz），DRI 八维中的 F0_std 维度（语言迟缓信号，越小越异常由 DRI 归一化处理）。
- voice_ratio：语音活动占比（VAD 能量阈值），语速/交流信号的辅助特征。

用法：
    from audio_extractor import AudioExtractor

    ext = AudioExtractor()
    r = ext.extract_video_audio("video.mp4")   # {"mfccs": (T,64), "f0_std": 30.2, "voice_ratio": 0.45}
    r = ext.extract_wav("audio.wav")           # 直接分析 wav
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np

# 与 MPDD 训练一致：16kHz、64 维 MFCC、n_fft=2048、hop=512
TARGET_SR = 16000
N_MFCC = 64
N_FFT = 2048
HOP = 512
# 基频估计范围（人声 F0 约 80~400Hz，pyin 需宽一点）
F0_MIN = 50.0
F0_MAX = 600.0


class AudioExtractor:
    """音频特征提取：ffmpeg 拆音轨 -> librosa 特征。"""

    def __init__(self, ffmpeg_path: str = "ffmpeg", sr: int = TARGET_SR) -> None:
        self.ffmpeg_path = ffmpeg_path
        self.sr = sr
        self.last_ffmpeg_stderr: str = ""

    # ---- 内部：拆音轨 ----
    def _extract_audio_to_wav(self, media_path: str | Path, out_wav: Path, duration: float | None = None) -> bool:
        """从视频/音频文件（或 RTSP/RTMP 流）提取音频轨到 16kHz 单声道 wav。

        duration: 提取时长（秒）。直播流无固定终点，必须传；本地文件可省略（全量）。
        """
        cmd = [
            self.ffmpeg_path, "-y", "-i", str(media_path),
        ]
        if duration is not None:
            cmd += ["-t", str(duration)]
        cmd += [
            "-vn", "-acodec", "pcm_s16le", "-ar", str(self.sr), "-ac", "1",
            str(out_wav),
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=180,
            )
            self.last_ffmpeg_stderr = proc.stderr or ""
            return out_wav.exists() and out_wav.stat().st_size > 0
        except subprocess.TimeoutExpired as exc:
            self.last_ffmpeg_stderr = str(exc)
            return False
        except FileNotFoundError as exc:
            self.last_ffmpeg_stderr = str(exc)
            return False

    # ---- 特征提取 ----
    def _load_audio(self, wav_path: Path) -> tuple[np.ndarray, int]:
        y, sr = librosa.load(str(wav_path), sr=self.sr, mono=True)
        return y, sr

    @staticmethod
    def extract_mfccs(y: np.ndarray, sr: int) -> np.ndarray:
        """波形 -> (T, 64) MFCC 特征（与 MPDD 训练一致）。"""
        mfcc = librosa.feature.mfcc(
            y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP
        )
        return mfcc.T.astype(np.float32)

    @staticmethod
    def extract_f0_std(y: np.ndarray, sr: int) -> float | None:
        """波形 -> 基频标准差（Hz）；无语音段返回 None。"""
        if len(y) < sr // 4:  # 少于 0.25 秒无法估计
            return None
        f0, voiced, _ = librosa.pyin(y, fmin=F0_MIN, fmax=F0_MAX, sr=sr)
        voiced_f0 = f0[~np.isnan(f0)]
        if len(voiced_f0) < 10:
            return None
        return float(np.std(voiced_f0))

    @staticmethod
    def extract_voice_ratio(y: np.ndarray, sr: int) -> float:
        """波形 -> 语音活动占比（0~1），基于短时能量阈值。"""
        frame_len = int(0.03 * sr)  # 30ms 帧
        hop = int(0.02 * sr)
        if len(y) < frame_len:
            return 0.0
        n_frames = 1 + (len(y) - frame_len) // hop
        rms = np.array([
            np.sqrt(np.mean(y[i * hop:i * hop + frame_len] ** 2))
            for i in range(n_frames)
        ])
        if len(rms) == 0:
            return 0.0
        threshold = max(0.01, float(np.median(rms)) * 2.0)
        return float(np.mean(rms > threshold))

    # ---- 对外接口 ----
    def analyze_wav(self, wav_path: str | Path) -> dict[str, Any] | None:
        """分析 wav 文件 -> {"mfccs": (T,64), "f0_std": float|None, "voice_ratio": float}。"""
        wav = Path(wav_path)
        if not wav.exists() or wav.stat().st_size == 0:
            return None
        y, sr = self._load_audio(wav)
        if len(y) < self.sr // 8:  # 太短
            return None
        return {
            "mfccs": self.extract_mfccs(y, sr),
            "f0_std": self.extract_f0_std(y, sr),
            "voice_ratio": self.extract_voice_ratio(y, sr),
        }

    def analyze_media(self, media_path: str | Path, duration: float | None = None) -> dict[str, Any] | None:
        """分析视频/音频文件或 RTSP/RTMP 流（ffmpeg 拆音轨）-> 同上；无音轨或失败返回 None。

        duration: 提取时长（秒）。直播流建议 20~30 秒；本地文件可省略（全量）。
        """
        media = str(media_path)
        is_stream = media.lower().startswith(("rtsp", "rtmp", "http", "https"))
        if not is_stream and not Path(media).exists():
            raise FileNotFoundError(f"Media not found: {media}")
        with tempfile.TemporaryDirectory(prefix="audio_") as td:
            wav = Path(td) / "audio.wav"
            if not self._extract_audio_to_wav(media, wav, duration=duration):
                return None
            return self.analyze_wav(wav)


if __name__ == "__main__":
    import sys

    ext = AudioExtractor()
    if len(sys.argv) > 1:
        r = ext.analyze_media(sys.argv[1])
        if r is None:
            print("音频提取失败或无音轨")
        else:
            print(f"MFCCs: {r['mfccs'].shape} | F0_std: {r['f0_std']} | 语音占比: {r['voice_ratio']:.2f}")
    else:
        # 自测：440Hz 正弦波（F0 应稳定，std 小）
        import math

        sr = 16000
        t = np.arange(sr * 2) / sr
        y = 0.5 * np.sin(2 * math.pi * 440 * t).astype(np.float32)
        m = AudioExtractor.extract_mfccs(y, sr)
        f0_std = AudioExtractor.extract_f0_std(y, sr)
        print(f"自测 440Hz 正弦: MFCCs {m.shape} | F0_std {f0_std:.2f} Hz (应接近 0)")
