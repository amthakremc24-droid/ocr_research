import torch

from models.backbone import ResNetSEBackbone
from modules.sequence_converter import SequenceConverter

backbone = ResNetSEBackbone()
converter = SequenceConverter()

x = torch.randn(2, 1, 64, 256)

features = backbone(x)

print("Backbone output:", features.shape)

seq = converter(features)

print("Sequence output:", seq.shape)