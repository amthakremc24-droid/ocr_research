import torch
import torch.nn as nn

class BiLSTM(nn.Module):

    
    def __init__(
        self,
        input_dim=512,
        hidden_dim=256,
        num_layers=2
    ):
        super(BiLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

    def forward(self, x):

        self.lstm.flatten_parameters()

        out, _ = self.lstm(x)

        return out

    

