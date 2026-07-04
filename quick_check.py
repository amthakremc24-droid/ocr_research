# quick_check.py
import torch
from models.ocr_model import OCRModel

model = OCRModel(num_classes=99).cuda().eval()
dummy = torch.randn(1, 1, 64, 384).cuda()  # match your actual input shape

with torch.no_grad():
    logits = model(dummy)

print("Logits shape:", logits.shape)  # [B, T, C]
print("T (timesteps):", logits.shape[1])