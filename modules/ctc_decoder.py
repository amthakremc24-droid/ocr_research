import torch
import torch.nn as nn

class CTCDecoder(nn.Module):

    def __init__(
        self,
        input_dim=512,
        num_classes=99
    ):
        super(CTCDecoder, self).__init__()

        self.fc = nn.Linear(
            input_dim,
            num_classes
        )

    def forward(self, x):

        # x:
        # [B, T, C]

        logits = self.fc(x)

        return logits

