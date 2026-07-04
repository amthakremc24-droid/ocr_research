
import torch
import torch.nn as nn


# =====================================================
# ADAPTIVE FUSION V2
# =====================================================
class AdaptiveFusion(nn.Module):

    def __init__(
        self,
        feature_dim=512,
        dropout=0.1
    ):
        super(AdaptiveFusion, self).__init__()

        # ---------------------------------------------
        # LOCAL PROJECTION
        # ---------------------------------------------
        self.local_fc = nn.Sequential(

            nn.Linear(
                feature_dim,
                feature_dim
            ),

            nn.LayerNorm(
                feature_dim
            ),

            nn.GELU()
        )

        # ---------------------------------------------
        # GLOBAL PROJECTION
        # ---------------------------------------------
        self.global_fc = nn.Sequential(

            nn.Linear(
                feature_dim,
                feature_dim
            ),

            nn.LayerNorm(
                feature_dim
            ),

            nn.GELU()
        )

        # ---------------------------------------------
        # GATING NETWORK
        # ---------------------------------------------
        self.gate = nn.Sequential(

            nn.Linear(
                feature_dim * 2,
                feature_dim
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                feature_dim,
                feature_dim
            ),

            nn.Sigmoid()
        )

        # ---------------------------------------------
        # OUTPUT NORMALIZATION
        # ---------------------------------------------
        self.norm = nn.LayerNorm(
            feature_dim
        )

    def forward(
        self,
        local_feat,
        global_feat
    ):

        # ---------------------------------------------
        # LOCAL FEATURES
        # ---------------------------------------------
        local_proj = self.local_fc(
            local_feat
        )

        # ---------------------------------------------
        # GLOBAL FEATURES
        # ---------------------------------------------
        global_proj = self.global_fc(
            global_feat
        )

        # ---------------------------------------------
        # CONCAT FEATURES
        # ---------------------------------------------
        combined = torch.cat(
            [local_proj, global_proj],
            dim=-1
        )

        # ---------------------------------------------
        # DYNAMIC GATE
        # ---------------------------------------------
        fusion_weight = self.gate(
            combined
        )

        # ---------------------------------------------
        # ADAPTIVE FUSION
        # ---------------------------------------------
        fused = (
            fusion_weight * global_proj
            +
            (1 - fusion_weight)
            * local_proj
        )

        # ---------------------------------------------
        # NORMALIZATION
        # ---------------------------------------------
        fused = self.norm(fused)

        return fused

