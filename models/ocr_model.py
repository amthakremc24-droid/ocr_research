import torch
import torch.nn as nn

from models.backbone import ConvNeXtBackbone

from modules.sequence_converter import SequenceConverter
from modules.gated_cnn import GatedCNN
from modules.transformer_encoder import TransformerEncoder
from modules.adaptive_fusion import AdaptiveFusion
from modules.bilstm import BiLSTM
from modules.ctc_decoder import CTCDecoder


class OCRModel(nn.Module):

    def __init__(self, num_classes=99):

        super(OCRModel, self).__init__()

        # =================================================
        # PRETRAINED CONVNEXT BACKBONE
        # =================================================
        self.backbone = ConvNeXtBackbone()

        # =================================================
        # SEQUENCE CONVERTER
        # =================================================
        self.converter = SequenceConverter()

        # =================================================
        # GATED CNN
        # =================================================
        self.gatedcnn = GatedCNN()

        # =================================================
        # TRANSFORMER
        # =================================================
        self.transformer = TransformerEncoder()

        # =================================================
        # ADAPTIVE FUSION
        # =================================================
        self.fusion = AdaptiveFusion()

        # =================================================
        # BILSTM
        # =================================================
        self.bilstm = BiLSTM()

        # =================================================
        # CTC DECODER
        # =================================================
        self.decoder = CTCDecoder(
            num_classes=num_classes
        )

    # =====================================================
    # FORWARD
    # =====================================================
    def forward(self, x):

        # =================================================
        # BACKBONE FEATURES
        # =================================================
        features = self.backbone(x)

        # =================================================
        # SEQUENCE CONVERSION
        # =================================================
        local_feat = self.converter(features)

        # =================================================
        # LOCAL CONTEXT
        # =================================================
        local_feat = self.gatedcnn(local_feat)

        # =================================================
        # GLOBAL CONTEXT
        # =================================================
        global_feat = self.transformer(local_feat)

        # =================================================
        # FUSION
        # =================================================
        fused = self.fusion(
            local_feat,
            global_feat
        )

        # =================================================
        # SEQUENCE REFINEMENT
        # =================================================
        refined = self.bilstm(fused)

        # =================================================
        # LOGITS
        # =================================================
        logits = self.decoder(refined)

        return logits