from ultralytics import YOLO

# 加载预训练模型（会自动下载）    Nano、Small、Medium、Large、XLarge
# model = YOLO("yolo26n.pt")

model = YOLO("yolo26m.pt")


# 对一张图片进行推理
results = model("https://ultralytics.com/images/bus.jpg")

# 显示带有检测框的结果
results[0].show()