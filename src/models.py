import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """LSTM model for Remaining Useful Life prediction."""

    def __init__(
        self,
        input_size: int = 16,
        hidden_size: int = 64,
        num_layers: int = 1
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.output_layer = nn.Linear(
            hidden_size,
            1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_output, _ = self.lstm(x)

        last_time_step = lstm_output[:, -1, :]

        prediction = self.output_layer(last_time_step)

        return prediction


class TransformerRULModel(nn.Module):
    """Transformer model for Remaining Useful Life prediction."""

    def __init__(
        self,
        input_size: int = 16,
        window_length: int = 30,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()

        self.input_projection = nn.Linear(
            input_size,
            d_model
        )

        self.positional_embedding = nn.Parameter(
            torch.zeros(1, window_length, d_model)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.output_layer = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = self.input_projection(x)

        x = x + self.positional_embedding[:, :x.size(1), :]

        x = self.transformer_encoder(x)

        last_time_step = x[:, -1, :]

        return self.output_layer(last_time_step)
