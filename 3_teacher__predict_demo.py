# -*- coding: utf-8 -*-
"""
图片 / 视频 / 批量推理精讲
演示 conf 对比、结果解析、端到端开关、文件夹批量推理。
"""

from pathlib import Path
import sys

from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.common import print_detections, ensure_dir


def predict_one_image(model: YOLO, image: str, conf: float, tag: str) -> None:
    """对单张图推理并打印结果。"""
    out_dir = ensure_dir(Path(__file__).parent / "runs")  # 保存路径
    results = model.predict(
        source=image,  # 图片路径
        conf=conf,  # 置信度 只保留 置信度 > conf 的检测框，低于阈值的会被丢弃 默认0.25
        imgsz=640,  # 图像大小 默认640
        save=True,  # 保存结果
        project=str(out_dir),  # 保存路径
        name=f"conf_{tag}",  # 保存名称
        exist_ok=True,  # 是否覆盖保存
    )
    print(f"\n=== conf={conf} ({tag}) ===")
    print_detections(results[0], model.names)


def predict_video(model: YOLO, video: str) -> None:
    """对视频文件推理。"""
    out_dir = ensure_dir(Path(__file__).parent / "runs")  # 保存路径
    model.predict(
        source=video,  # 视频路径
        conf=0.45,  # 置信度 只保留 置信度 > conf 的检测框，低于阈值的会被丢弃 默认0.25
        imgsz=640,  # 图像大小 默认640
        save=True,  # 保存结果
        project=str(out_dir),  # 保存路径
        name="video",  # 保存名称
        exist_ok=True,  # 是否覆盖保存
    )
    print(f"视频推理完成，结果目录: {out_dir / 'video'}")  # 打印保存路径


def predict_folder(model: YOLO, folder: str) -> None:
    """对文件夹内所有图片批量推理。"""
    out_dir = ensure_dir(Path(__file__).parent / "runs")  # 保存路径
    results = model.predict(
        source=folder,  # 文件夹路径
        conf=0.5,  # 置信度 只保留 置信度 > conf 的检测框，低于阈值的会被丢弃 默认0.25
        save=True,  # 保存结果
        project=str(out_dir),  # 保存路径
        name="batch",  # 保存名称
        exist_ok=True,  # 是否覆盖保存
    )
    print(f"\n批量推理完成，共 {len(results)} 张")  # 打印批量推理完成


def compare_end2end(model: YOLO, image: str) -> None:
    """
    对比端到端头（默认，无需 NMS）与传统 one-to-many 头。
    入门默认使用 end2end=True 即可。
    """
    print("\n=== 默认端到端 (end2end=True) ===")
    r1 = model.predict(image, conf=0.5, end2end=True, verbose=False)  # verbose 控制是否在终端打印推理过程的日志信息。
    print_detections(r1[0], model.names)

    print("\n=== 传统头 (end2end=False, 需 NMS) ===")
    r2 = model.predict(image, conf=0.5, end2end=False, verbose=False)
    print_detections(r2[0], model.names)


def main() -> None:
    model = YOLO("yolo26n.pt")
    image = "bus.jpg"  # 改成你的图片

    # 1) 不同置信度对比
    # predict_one_image(model, image, conf=0.25, tag="025")
    # predict_one_image(model, image, conf=0.60, tag="060")

    # 2) 端到端 vs 传统头
    # compare_end2end(model, image)

    # 3) 视频推理（准备好 video.mp4 后取消注释）
    # predict_video(model, "video.mp4")

    # 4) 文件夹批量（准备好 images/ 后取消注释）
    # predict_folder(model, "images")
    predict_one_image(model, "bus.jpg", conf=0.5, tag="demo")


if __name__ == "__main__":
    main()
