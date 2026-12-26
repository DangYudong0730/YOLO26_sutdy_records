from ultralytics import YOLO

model = YOLO("yolo26n.pt")  # 加载预训练权重
results = model.train(data="coco8.yaml", epochs=100, imgsz=640)