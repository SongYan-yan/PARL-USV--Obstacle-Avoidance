import torch
import torch.nn as nn

class ConcatResidualPredictor(nn.Module):
    def __init__(self, sequence_input_size=6, control_input_size=3, hidden_size=128,
                 output_size=3, prediction_steps=60, num_layers=2, dropout=0.3):
        super().__init__()
        self.prediction_steps = prediction_steps
        self.gru = nn.GRU(sequence_input_size, hidden_size, num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0, bidirectional=False)
        self.control_gru = nn.GRU(control_input_size, 64, 1, batch_first=True)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size + 64, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, prediction_steps * output_size)
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name:
                if param.dim() >= 2:
                    if 'gru' in name:
                        nn.init.orthogonal_(param)
                    else:
                        nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

    def forward(self, x_sequence, x_control):
        batch_size = x_sequence.shape[0]
        gru_out, _ = self.gru(x_sequence)
        hist_feat = gru_out[:, -1, :]
        control_out, _ = self.control_gru(x_control)
        control_feat = control_out[:, -1, :]
        combined = torch.cat([hist_feat, control_feat], dim=1)
        output = self.decoder(combined)
        return output.view(batch_size, self.prediction_steps, 3)
