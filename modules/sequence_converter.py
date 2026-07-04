
import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================
# SEQUENCE CONVERTER V2
# =====================================================
class SequenceConverter(nn.Module):

    def __init__(
        self,
        input_channels=512
    ):
        super(SequenceConverter, self).__init__()

        # ---------------------------------------------
        # HEIGHT ATTENTION
        # ---------------------------------------------
        self.attention = nn.Sequential(

            nn.Conv2d(
                input_channels,
                input_channels // 4,
                kernel_size=1
            ),

            nn.ReLU(),

            nn.Conv2d(
                input_channels // 4,
                1,
                kernel_size=1
            )
        )

    def forward(self, x):

        # ---------------------------------------------
        # INPUT:
        # [B, C, H, W]
        # ---------------------------------------------
        b, c, h, w = x.size()

        # ---------------------------------------------
        # ATTENTION MAP
        # [B,1,H,W]
        # ---------------------------------------------
        attn = self.attention(x)

        # ---------------------------------------------
        # SOFTMAX OVER HEIGHT
        # ---------------------------------------------
        attn = F.softmax(
            attn,
            dim=2
        )

        # ---------------------------------------------
        # WEIGHTED FEATURE SUM
        # ---------------------------------------------
        x = x * attn

        x = x.sum(dim=2)

        # ---------------------------------------------
        # [B,C,W] -> [B,W,C]
        # ---------------------------------------------
        x = x.permute(0, 2, 1)

        return x

