from pathlib import Path

from ultralytics import YOLO

project_dir = Path(__file__).resolve().parent
image_path = Path(r"E:\Desktop\YOLO26_sutdy_records\学习记录\10_搞怪1.jpg")
model = YOLO(str(project_dir / "yolo26n-pose.pt")) # 加载模型
results = model.predict( # 推理
    ##"https://ultralytics.com/images/zidane.jpg", # 图像路径

    str(image_path),
    imgsz=640, # 图像大小
    conf=0.3, # 置信度阈值
    save=True, # 保存结果
) # 推理结果

for res in results:
    kpts = res.keypoints.data  # shape: [num_obj,17,3] x,y,vis 关键点 x,y,可见性
    print('kpts:', kpts)
    res.show() # 显示结果
