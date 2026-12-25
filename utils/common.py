# -*- coding: utf-8 -*-
"""
公共工具：路径解析、结果打印、简易 FPS 统计。
供各讲次示例脚本复用。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any


def project_root() -> Path:
    """返回 project 目录根路径。"""
    return Path(__file__).resolve().parent.parent


def ensure_dir(path: str | Path) -> Path:
    """确保目录存在并返回 Path。"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def print_detections(result: Any, names: dict) -> None:
    """
    打印单张图的检测结果。

    Args:
        result: Ultralytics Results 对象（单张）
        names: 类别 id -> 名称 映射
    """
    if result.boxes is None or len(result.boxes) == 0: # 如果检测结果为空，则打印未检测到目标
        print("  （未检测到目标）")
        return

    for i, box in enumerate(result.boxes): # 遍历检测结果 Boxes，可以理解为「这一张图里所有检测到的目标框」。
        cls_id = int(box.cls[0]) # 类别id
        conf = float(box.conf[0]) # 置信度
        xyxy = box.xyxy[0].tolist() # 边界框坐标
        name = names.get(cls_id, str(cls_id)) # 类别名称
        print(
            f"  [{i}] {name:16s} conf={conf:.3f} " # 打印检测结果
            f"xyxy=[{xyxy[0]:.1f}, {xyxy[1]:.1f}, {xyxy[2]:.1f}, {xyxy[3]:.1f}]" # 打印边界框坐标
        )


class FpsCounter:
    """简易滑动平均 FPS 计数器。"""

    def __init__(self, window: int = 30) -> None:
        self.window = window
        self._ts: list[float] = []

    def tick(self) -> float:
        """记录一帧并返回当前平均 FPS。"""
        now = time.time()
        self._ts.append(now)
        if len(self._ts) > self.window:
            self._ts.pop(0)
        if len(self._ts) < 2:
            return 0.0
        dt = self._ts[-1] - self._ts[0]
        if dt <= 0:
            return 0.0
        return (len(self._ts) - 1) / dt
