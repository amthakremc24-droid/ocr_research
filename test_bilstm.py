import torch

from models.backbone import ResNetSEBackbone

from modules.sequence_converter import SequenceConverter
from modules.gated_cnn import GatedCNN
from modules.transformer_encoder import TransformerEncoder
from modules.adaptive_fusion import AdaptiveFusion
from modules.bilstm import BiLSTM

backbone = ResNetSEBackbone()

converter = SequenceConverter()

gatedcnn = GatedCNN()

transformer = TransformerEncoder()

fusion = AdaptiveFusion()

bilstm = BiLSTM()

x = torch.randn(2, 1, 64, 256)

features = backbone(x)

local_feat = converter(features)

local_feat = gatedcnn(local_feat)

global_feat = transformer(local_feat)

fused = fusion(local_feat, global_feat)

print("Fused feature:", fused.shape)

out = bilstm(fused)

print("BiLSTM output:", out.shape)
