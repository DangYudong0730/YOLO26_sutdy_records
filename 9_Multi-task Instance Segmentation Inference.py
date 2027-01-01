from ultralytics import YOLO

model = YOLO("yolo26n-seg.pt")  # 自动下载预训练权重

results = model.predict(  # 推理
    source="https://ultralytics.com/images/bus.jpg",  # 图像路径
    imgsz=640,  # 图像大小
    conf=0.4,  # 置信度阈值
    save=True,  # 保存结果
    device="cpu"  # 设备
)

res = results[0]
boxes = res.boxes  # 检测框
print('boxes:', boxes)
masks = res.masks.data  # mask张量 [N,H,W]
print('masks:', masks)
polygons = res.masks.xy  # 多边形轮廓
print('polygons:', polygons)
res.show()  # 显示结果