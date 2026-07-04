import torch

from models.backbone import ResNetSEBackbone
from modules.sequence_converter import SequenceConverter
from modules.gated_cnn import GatedCNN

backbone = ResNetSEBackbone()
converter = SequenceConverter()
gatedcnn = GatedCNN()

x = torch.randn(2, 1, 64, 256)

features = backbone(x)

seq = converter(features)

print("Sequence shape:", seq.shape)

out = gatedcnn(seq)

print("GatedCNN output:", out.shape)