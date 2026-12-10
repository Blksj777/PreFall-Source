"""画面静止闸门：区分「相机在动」和「人体在动」。

背景：摄像头是 360 度可手动转动的云台摄像头。云台转动时画面全局运动，
所有基于画面坐标的姿态信号（倾斜角、下坠加速度、步态、跌倒特征）都会
被相机自身运动污染。本模块提供一个「闸门」：判定画面是否处于静止状态。

核心思路：
    相邻帧的绝对帧差中，**显著变化像素的占比**（帧差 > 阈值 的像素比例）。
    - 相机转动 → 画面内容整体平移，纹理/边缘区域几乎全部显著变化 → 占比高
    - 人走路/挥手 → 只有人体局部变化，背景占多数像素几乎不变 → 占比低
    相比「中位数」，显著变化比例不受画面平滑区域（墙/地板）的压制，
    在真实客厅画面（平滑区 + 纹理区混合）上区分度实测良好：
      静止 0%、相机平移 39%~50%、人体局部运动 3.8%。

典型用法：
    from frame_stability import compute_motion_score, is_stable, scene_similarity

    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    score = compute_motion_score(gray, prev_gray)   # 每帧算一次
    if not is_stable(score, config.motion_threshold):
        ...  # 云台转动中，跳过姿态分析
    if scene_similarity(gray, baseline_gray) > config.scene_change_threshold:
        ...  # 转动到新方向，重新检测危险区域
"""

from __future__ import annotations

import cv2
import numpy as np

# 帧差计算用的降采样尺寸：够判断全局运动，CPU 上快很多
MOTION_SCALE = (128, 72)
# 像素帧差超过该值视为「显著变化」
SIGNIFICANT_CHANGE = 12


def compute_motion_score(frame_gray: np.ndarray, prev_gray: np.ndarray) -> float:
    """估计相邻两帧的全局运动幅度。

    Args:
        frame_gray: 当前帧灰度图。
        prev_gray: 上一帧灰度图。

    Returns:
        显著变化像素占比（0~1）。越大表示全局运动越明显（相机在转）；
        局部运动（人体）几乎不影响。
    """
    small = cv2.resize(frame_gray, MOTION_SCALE, interpolation=cv2.INTER_LINEAR)
    prev_small = cv2.resize(prev_gray, MOTION_SCALE, interpolation=cv2.INTER_LINEAR)
    diff = cv2.absdiff(prev_small, small)
    return float((diff > SIGNIFICANT_CHANGE).mean())


def is_stable(motion_score: float, threshold: float) -> bool:
    """运动分数低于阈值视为画面静止（云台未在转动）。"""
    return motion_score < threshold


def scene_similarity(frame_gray: np.ndarray, baseline_gray: np.ndarray) -> float:
    """当前帧与基线帧的平均绝对像素差（0~255）。

    用于判断背景是否「大变样」（云台转到新方向）。人体走动造成的局部差异
    平均值通常不高，转到完全不同方向时平均值显著升高。
    """
    small = cv2.resize(frame_gray, MOTION_SCALE, interpolation=cv2.INTER_LINEAR)
    baseline_small = cv2.resize(baseline_gray, MOTION_SCALE, interpolation=cv2.INTER_LINEAR)
    diff = cv2.absdiff(small, baseline_small)
    return float(np.mean(diff))


def is_scene_changed(diff_score: float, threshold: float) -> bool:
    """场景差异高于阈值视为「转到新方向」或「画面结构大变」。"""
    return diff_score > threshold
