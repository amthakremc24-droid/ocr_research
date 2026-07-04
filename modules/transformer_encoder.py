
import math

import torch
import torch.nn as nn


# =====================================================
# POSITIONAL ENCODING
# =====================================================
class PositionalEncoding(nn.Module):

    def __init__(
        self,
        d_model=512,
        max_len=1000
    ):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(
            max_len,
            d_model
        )

        position = torch.arange(
            0,
            max_len,
            dtype=torch.float
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2
            ).float()
            *
            (
                -math.log(10000.0)
                / d_model
            )
        )

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term
        )

        pe = pe.unsqueeze(0)

        self.register_buffer(
            'pe',
            pe
        )

    def forward(self, x):

        # x:
        # [B, T, C]

        seq_len = x.size(1)

        x = x + self.pe[:, :seq_len]

        return x


# =====================================================
# TRANSFORMER ENCODER V2
# =====================================================
class TransformerEncoder(nn.Module):

    def __init__(
        self,
        d_model=512,
        nhead=8,
        num_layers=4,
        dim_feedforward=2048,
        dropout=0.2
    ):
        super(TransformerEncoder, self).__init__()

        # ---------------------------------------------
        # POSITIONAL ENCODING
        # ---------------------------------------------
        self.positional_encoding = (
            PositionalEncoding(
                d_model=d_model
            )
        )

        # ---------------------------------------------
        # ENCODER LAYER
        # ---------------------------------------------
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )

        # ---------------------------------------------
        # TRANSFORMER STACK
        # ---------------------------------------------
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # ---------------------------------------------
        # LAYER NORM
        # ---------------------------------------------
        self.norm = nn.LayerNorm(
            d_model
        )

    def forward(self, x):

        # ---------------------------------------------
        # POSITIONAL ENCODING
        # ---------------------------------------------
        x = self.positional_encoding(x)

        # ---------------------------------------------
        # TRANSFORMER
        # ---------------------------------------------
        out = self.encoder(x)

        # ---------------------------------------------
        # NORMALIZATION
        # ---------------------------------------------
        out = self.norm(out)

        return out


# import torch
# import torch.nn as nn


# class TransformerEncoder(nn.Module):
#     def __init__(
#         self,
#         d_model=512,
#         nhead=8,
#         num_layers=2,
#         dim_feedforward=1024,
#         dropout=0.1
#     ):
#         super(TransformerEncoder, self).__init__()

#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=dim_feedforward,
#             dropout=dropout,
#             batch_first=True
#         )

#         self.encoder = nn.TransformerEncoder(
#             encoder_layer,
#             num_layers=num_layers
#         )

#     def forward(self, x):

#         # x:
#         # [B, T, C]

#         out = self.encoder(x)

#         return out