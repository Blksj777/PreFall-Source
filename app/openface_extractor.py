# -*- coding: utf-8 -*-
"""OpenFace 709 维面部特征提取封装。

调用 OpenFace 官方 FeatureExtraction.exe 提取特征（与 MPDD 训练数据同构）：
    - 单张图片  -> 1 行 709 维
    - 图片目录  -> (T, 709)，每行一张图
    - 视频      -> (T, 709)，每行一帧

输出 CSV 为 714 列 = 5 个元信息列（frame, face_id, timestamp, confidence, success）
+ 709 个特征列（gaze/eye_lmk/pose/AU/landmarks），本封装自动去掉元信息列。

用法：
    from openface_extractor import OpenFaceExtractor

    ext = OpenFaceExtractor()                    # 默认找 tools/openface 下的 exe
    feat = ext.extract_video("video.mp4")        # (T, 709) 或 None
    feat = ext.extract_image("face.jpg")         # (709,) 或 None
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

_CANDIDATES = [
    BASE_DIR / "tools" / "openface" / "extracted" / "OpenFace_2.2.0_win_x64" / "FeatureExtraction.exe",
    BASE_DIR / "tools" / "openface" / "OpenFace_2.2.0_win_x64" / "FeatureExtraction.exe",
]


def _find_default_exe() -> Path:
    for p in _CANDIDATES:
        if p.exists():
            return p
    return _CANDIDATES[0]


DEFAULT_EXE = _find_default_exe()

# OpenFace 输出 CSV 的前 5 个元信息列（非特征），与 MPDD 训练数据一致
META_COLUMNS = ["frame", "face_id", "timestamp", "confidence", "success"]


class OpenFaceExtractor:
    """OpenFace 特征提取封装（Windows 预编译版）。"""

    def __init__(self, exe_path: str | Path = DEFAULT_EXE, work_dir: str | Path | None = None) -> None:
        self.exe_path = Path(exe_path)
        self.work_dir = Path(work_dir) if work_dir else self.exe_path.parent
        if not self.exe_path.exists():
            raise FileNotFoundError(f"FeatureExtraction.exe not found: {self.exe_path}")

    # ---- 内部：调用 exe 并读取输出 CSV ----
    def _run(self, args: list[str], out_dir: Path) -> Path | None:
        """运行 FeatureExtraction.exe，返回输出 CSV 路径（无输出则 None）。"""
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [str(self.exe_path), *args, "-out_dir", str(out_dir)]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.exe_path.parent),  # exe 用相对路径读 model/
                capture_output=True,
                text=True,
                timeout=3600,
            )
        except subprocess.TimeoutExpired:
            print(f"[OPENFACE] 提取超时: {args}")
            return None

        # 找到新生成的 CSV（out_dir 里最近修改的）
        csvs = sorted(out_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        return csvs[0] if csvs else None

    def _read_features(self, csv_path: Path) -> np.ndarray | None:
        """读 CSV -> (T, 709) 特征数组；无人脸帧过滤；全无人脸返回 None。"""
        df = pd.read_csv(csv_path)
        if df.empty:
            return None
        # 过滤未检测到人脸的行（success=0）
        if "success" in df.columns:
            df = df[df["success"].astype(float) > 0]
        if df.empty:
            return None
        # 去掉 5 个元信息列，剩余应为 709 特征列
        feat_cols = [c for c in df.columns if c not in META_COLUMNS]
        if len(feat_cols) != 709:
            # 容错：直接取最后 709 列
            feat_cols = df.columns[-709:].tolist()
        feat = df[feat_cols].to_numpy(dtype=np.float32)
        # 替换 NaN（OpenFace 未预测的 AU 等可能为 0 或 NaN）
        feat = np.nan_to_num(feat, nan=0.0)
        return feat

    # ---- 对外接口 ----
    def extract_image(self, image_path: str | Path, out_dir: str | Path | None = None) -> np.ndarray | None:
        """单张图片 -> (709,) 特征；检测不到人脸返回 None。"""
        img = Path(image_path)
        if not img.exists():
            raise FileNotFoundError(f"Image not found: {img}")
        out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="of_"))
        csv_path = self._run(["-f", str(img.resolve())], out)
        if csv_path is None:
            return None
        feat = self._read_features(csv_path)
        if feat is None or len(feat) == 0:
            return None
        return feat[0]

    def extract_images(self, image_dir: str | Path, out_dir: str | Path | None = None) -> np.ndarray | None:
        """目录内所有图片 -> (T, 709)；无可用人脸返回 None。"""
        d = Path(image_dir)
        if not d.is_dir():
            raise FileNotFoundError(f"Directory not found: {d}")
        out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="of_"))
        csv_path = self._run(["-fdir", str(d.resolve())], out)
        if csv_path is None:
            return None
        return self._read_features(csv_path)

    def extract_video(
        self,
        video_path: str | Path,
        out_dir: str | Path | None = None,
        sample_step: int = 2,
        max_frames: int = 0,
    ) -> np.ndarray | None:
        """视频 -> (T, 709)，每帧一行；无可用人脸返回 None。

        实现：OpenCV 抽帧成图片序列 -> OpenFace -fdir 批量提取。
        绕开 OpenFace 自带视频解码（对部分编码静默失败），并支持抽帧采样。

        Args:
            video_path: 视频文件路径。
            out_dir: 输出目录（默认临时目录）。
            sample_step: 每 N 帧抽 1 帧（30fps 视频 sample_step=2 即 15fps）。
            max_frames: 最多处理的视频帧数（0 = 不限，测试用）。
        """
        import shutil

        import cv2

        vid = Path(video_path)
        if not vid.exists():
            raise FileNotFoundError(f"Video not found: {vid}")

        # 1) 抽帧到临时目录
        frame_dir = Path(tempfile.mkdtemp(prefix="of_frames_"))
        try:
            cap = cv2.VideoCapture(str(vid.resolve()))
            if not cap.isOpened():
                return None
            idx = 0
            saved = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % sample_step == 0:
                    frame_path = frame_dir / f"{saved:05d}.jpg"
                    cv2.imwrite(str(frame_path), frame)
                    saved += 1
                idx += 1
                if max_frames and idx >= max_frames:
                    break
            cap.release()
            if saved == 0:
                return None

            # 2) OpenFace 批量提取
            out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="of_"))
            csv_path = self._run(["-fdir", str(frame_dir.resolve())], out)
            if csv_path is None:
                return None
            return self._read_features(csv_path)
        finally:
            shutil.rmtree(frame_dir, ignore_errors=True)


if __name__ == "__main__":
    import sys

    ext = OpenFaceExtractor()
    print(f"OpenFace exe: {ext.exe_path}")
    if len(sys.argv) > 1:
        src = sys.argv[1]
        p = Path(src)
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            f = ext.extract_image(p)
            print(f"单图特征: {None if f is None else f.shape} {None if f is None else f[:3]}")
        else:
            f = ext.extract_video(p)
            print(f"视频特征: {None if f is None else f.shape}")
