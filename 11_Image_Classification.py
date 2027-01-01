from ultralytics import YOLO

model = YOLO("yolo26n-cls.pt")  # 加载模型
results = model("https://ultralytics.com/images/bus.jpg")  # 推理

res = results[0] # 推理结果
probs = res.probs  # 概率
top1_cls = probs.top1  # 类别id
top1_conf = probs.top1conf  # 置信度
print(f"top1类别id:{top1_cls},置信度:{top1_conf:.3f}")  # 打印类别id和置信度
res.show()  # 显示结果