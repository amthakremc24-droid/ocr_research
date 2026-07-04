
import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================
# GATED CNN V2
# =====================================================
class GatedCNN(nn.Module):

    def __init__(
        self,
        input_dim=512,
        hidden_dim=512,
        dropout=0.1
    ):
        super(GatedCNN, self).__init__()

        # ---------------------------------------------
        # MAIN CONV
        # ---------------------------------------------
        self.conv = nn.Conv1d(
            input_dim,
            hidden_dim,
            kernel_size=3,
            padding=1
        )

        # ---------------------------------------------
        # GATE CONV
        # ---------------------------------------------
        self.gate = nn.Conv1d(
            input_dim,
            hidden_dim,
            kernel_size=3,
            padding=1
        )

        # ---------------------------------------------
        # NORMALIZATION
        # ---------------------------------------------
        self.norm = nn.BatchNorm1d(
            hidden_dim
        )

        # ---------------------------------------------
        # DROPOUT
        # ---------------------------------------------
        self.dropout = nn.Dropout(
            dropout
        )

        # ---------------------------------------------
        # RESIDUAL PROJECTION
        # ---------------------------------------------
        self.residual = nn.Conv1d(
            input_dim,
            hidden_dim,
            kernel_size=1
        )

    def forward(self, x):

        # ---------------------------------------------
        # INPUT:
        # [B, T, C]
        # ---------------------------------------------
        residual = x

        x = x.permute(0, 2, 1)

        residual = residual.permute(
            0,
            2,
            1
        )

        # ---------------------------------------------
        # MAIN FEATURE
        # ---------------------------------------------
        conv_out = torch.tanh(
            self.conv(x)
        )

        # ---------------------------------------------
        # GATE
        # ---------------------------------------------
        gate_out = torch.sigmoid(
            self.gate(x)
        )

        # ---------------------------------------------
        # GATED OUTPUT
        # ---------------------------------------------
        out = conv_out * gate_out

        # ---------------------------------------------
        # NORMALIZATION
        # ---------------------------------------------
        out = self.norm(out)

        # ---------------------------------------------
        # DROPOUT
        # ---------------------------------------------
        out = self.dropout(out)

        # ---------------------------------------------
        # RESIDUAL CONNECTION
        # ---------------------------------------------
        residual = self.residual(
            residual
        )

        out = out + residual

        # ---------------------------------------------
        # OUTPUT:
        # [B, T, C]
        # ---------------------------------------------
        out = out.permute(0, 2, 1)

        return out

