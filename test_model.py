import torch

from models.ocr_model import OCRModel

model = OCRModel(num_classes=99)

x = torch.randn(2, 1, 64, 256)

logits = model(x)

print("Final logits shape:", logits.shape)
