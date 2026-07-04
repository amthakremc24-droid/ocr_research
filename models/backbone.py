# import torch
# import torch.nn as nn
# import timm


# class ConvNeXtBackbone(nn.Module):

#     def __init__(self):

#         super().__init__()

#         # =================================================
#         # PRETRAINED CONVNEXT
#         # =================================================
#         self.backbone = timm.create_model(
#             "convnext_tiny",
#             pretrained=True,
#             features_only=True
#         )

#         # =================================================
#         # OUTPUT PROJECTION
#         # =================================================
#         self.proj = nn.Conv2d(
#             768,
#             512,
#             kernel_size=1
#         )

#     # =====================================================
#     # FORWARD
#     # =====================================================
#     def forward(self, x):

#         # =================================================
#         # RGB CONVERSION
#         # =================================================
#         if x.shape[1] == 1:

#             x = x.repeat(1, 3, 1, 1)

#         # =================================================
#         # FEATURES
#         # =================================================
#         features = self.backbone(x)

#         # LAST FEATURE MAP
#         x = features[-1]

#         # =================================================
#         # PROJECT TO 512
#         # =================================================
#         x = self.proj(x)

#         return x





import torch
import torch.nn as nn
import timm

class ConvNeXtBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        # =================================================
        # PRETRAINED CONVNEXT — STAGE 3 OUTPUT (stride 16)
        # instead of stage 4 (stride 32)
        # =================================================
        self.backbone = timm.create_model(
            "convnext_tiny",
            pretrained=True,
            features_only=True,
            out_indices=(2,)
        )
        # =================================================
        # OUTPUT PROJECTION — 384 channels now, not 768
        # =================================================
        self.proj = nn.Conv2d(
            384,
            512,
            kernel_size=1
        )

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        features = self.backbone(x)
        x = features[-1]
        x = self.proj(x)
        return x