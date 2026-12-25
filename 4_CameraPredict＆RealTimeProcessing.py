# -*- coding: utf-8 -*-
"""
摄像头实时检测
source=0 为默认摄像头；也可换成 RTSP 地址或本地视频。
"""

from pathlib import Path
import sys

import cv2
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.common import FpsCounter  # noqa: E402


def run_predict_api(source: int | str = 0) -> None:
    """
    方式一：直接用 Ultralytics predict（最简单）。
    show=True 会弹出可视化窗口。
    """
    model = YOLO("yolo26n.pt")  # 加载模型
    results = model.predict(
        source=source,  # 视频源
        conf=0.45,  # 置信度
        imgsz=640,  # 图像大小
        show=True,  # 显示窗口
        stream=True,  # 流式，适合实时
    )  # 预测结果
    for _ in results:  # 必须消费生成器，摄像头才会真正打开
        pass


def run_opencv_loop(source: int | str = 0) -> None:
    """
    方式二：OpenCV 读帧 + 模型推理，方便叠加业务逻辑（ROI、计数等）。
    按 q 退出。
    """
    model = YOLO("yolo26n.pt")  # 加载模型
    cap = cv2.VideoCapture(source)  # 打开视频源
    if not cap.isOpened():  # 如果视频源无法打开，则抛出异常
        raise RuntimeError(f"无法打开视频源: {source}")

    fps = FpsCounter()  # 创建FPS计数器
    print("按键 q 退出窗口")

    while True:  # 循环读取视频帧
        ok, frame = cap.read()  # 读取视频帧
        if not ok:  # 如果视频帧无法读取，则退出循环
            break  # 退出循环

        results = model.predict(frame, conf=0.45, imgsz=640, verbose=False)  # 预测结果
        plotted = results[0].plot()  # 画框后的 BGR 图

        cur_fps = fps.tick()  # 计算FPS 并更新FPS计数器
        cv2.putText(  # 在图像上添加文本
            plotted,  # 图像
            f"FPS: {cur_fps:.1f}",  # 文本
            (12, 32),  # 位置
            cv2.FONT_HERSHEY_SIMPLEX,  # 字体
            1.0,  # 字体大小
            (0, 255, 0),  # 颜色
            2,  # 字体厚度
        )

        cv2.imshow("YOLO26 Webcam", plotted)  # 显示图像
        if cv2.waitKey(1) & 0xFF == ord("q"):  # 如果按下q键，则退出循环
            break  # 退出循环

    cap.release()  # 释放视频源
    cv2.destroyAllWindows()  # 关闭所有窗口


def main() -> None:
    """选择一种实时方式运行。"""
    # 本地摄像头
    source: int | str = 0
    # RTSP 示例：
    # source = "rtsp://user:pass@192.168.1.10:554/stream"
    # 本地视频：
    # source = "demo.mp4"

    run_predict_api(source)
    # run_opencv_loop(source)


if __name__ == "__main__":
    main()
