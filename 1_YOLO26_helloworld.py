import torch
import ultralytics
from ultralytics import YOLO
print(f"PyTorch版本: {torch.__version__}")
print(f"CPU是否可用: {torch.cpu.is_available()}") # 有CPU会显示True
print(f"Ultralytics版本: {ultralytics.__version__}")