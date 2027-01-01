from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
VIDEO_PATH = PROJECT_DIR / "E:\\Desktop\\YOLO26_sutdy_records\\学习记录\\10_搞怪2.mp4"
MODEL_PATH = PROJECT_DIR / "yolo26n-pose.pt"
OUTPUT_DIR = PROJECT_DIR / "runs" / "pose"
OUTPUT_PATH = OUTPUT_DIR / f"{VIDEO_PATH.stem}_pose.mp4"


def find_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg

    local_ffmpeg = Path(os.environ.get("APPDATA", "")) / "bilibili" / "ffmpeg" / "ffmpeg.exe"
    if local_ffmpeg.is_file():
        return str(local_ffmpeg)

    raise FileNotFoundError("找不到 FFmpeg。请将 ffmpeg 添加到 PATH 后重试。")


def main() -> None:
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(f"找不到视频文件: {VIDEO_PATH}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"找不到 YOLO 姿态模型: {MODEL_PATH}")

    capture = cv2.VideoCapture(str(VIDEO_PATH))
    if not capture.isOpened():
        raise RuntimeError(f"无法读取视频: {VIDEO_PATH}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError("无法读取视频的帧率或画面尺寸。")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    model = YOLO(str(MODEL_PATH))

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        f"{fps:.6f}",
        "-i",
        "pipe:0",
        "-i",
        str(VIDEO_PATH),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-shortest",
        "-movflags",
        "+faststart",
    ]

    print(f"输入视频: {VIDEO_PATH}")
    print(f"YOLO 模型: {MODEL_PATH.name}")
    print(f"输出视频: {OUTPUT_PATH}")
    print(f"视频参数: {width}x{height}, {fps:.2f} FPS, {frame_count} 帧")

    with tempfile.TemporaryDirectory(prefix="yolo_pose_", dir=OUTPUT_DIR) as temp_dir:
        temp_output = Path(temp_dir) / "pose_video.mp4"
        process = subprocess.Popen(
            [*command, str(temp_output)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        processed = 0
        try:
            for result in model.predict(
                source=str(VIDEO_PATH),
                stream=True,
                imgsz=640,
                conf=0.3,
                save=False,
                verbose=False,
            ):
                frame = result.plot(
                    boxes=False,
                    labels=False,
                    conf=False,
                    kpt_radius=3,
                    kpt_line=True,
                )
                process.stdin.write(frame.tobytes())
                processed += 1
                if processed % 300 == 0 or processed == frame_count:
                    print(f"姿态估计进度: {processed}/{frame_count} 帧")
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            ffmpeg_error = process.stderr.read().decode("utf-8", errors="replace")
            return_code = process.wait()

        if return_code != 0:
            raise RuntimeError(f"FFmpeg 编码失败: {ffmpeg_error.strip()}")
        if processed != frame_count:
            raise RuntimeError(f"视频处理不完整，只完成了 {processed}/{frame_count} 帧。")
        if not temp_output.is_file() or temp_output.stat().st_size == 0:
            raise RuntimeError("FFmpeg 没有生成有效的视频文件。")

        temp_output.replace(OUTPUT_PATH)

    print(f"姿态估计完成: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
