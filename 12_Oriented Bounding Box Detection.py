from ultralytics import YOLO

model = YOLO("yolo26n-obb.pt") # 加载模型
results = model.predict( # 推理
    source="https://ultralytics.com/images/boats.jpg", # 图像路径
    imgsz=640, # 图像大小
    conf=0.35, # 置信度阈值
    save=True, # 保存结果
) # 推理结果

res = results[0] # 推理结果
obb_data = res.obb.xywhr  # xc,yc,w,h,angle(弧度)
print("旋转框(中心、宽高、弧度角):", obb_data) # 打印旋转框(中心、宽高、弧度角)
# 8个坐标四点多边形 [x1,y1,x2,y2,x3,y3,x4,y4]
print("四边形四点坐标：", res.obb.xyxyxyxy) # 打印四边形四点坐标
res.show() # 显示结果