# import torch

# from models.backbone import ResNetSEBackbone
# from modules.sequence_converter import SequenceConverter
# from modules.gated_cnn import GatedCNN
# from modules.transformer_encoder import TransformerEncoder

# backbone = ResNetSEBackbone()
# converter = SequenceConverter()
# gatedcnn = GatedCNN()
# transformer = TransformerEncoder()

# x = torch.randn(2, 1, 64, 256)

# features = backbone(x)

# seq = converter(features)

# gated = gatedcnn(seq)

# print("GatedCNN output:", gated.shape)

# out = transformer(gated)

# print("Transformer output:", out.shape)

from utils.transformer_refiner import TransformerRefiner

refiner = TransformerRefiner()

samples = [

    "mistates",
    "mating",
    "serrings",
    "anower",
    "fogether",
    "explaineca"

]

for s in samples:

    corrected = refiner.refine(s)

    print(f"INPUT  : {s}")

    print(f"OUTPUT : {corrected}")

    print("-" * 40)

