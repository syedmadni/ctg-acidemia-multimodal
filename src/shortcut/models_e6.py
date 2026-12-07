"""Order-aware architectures for pre-registered experiment E6 (results/shortcut_e6/PREREGISTRATION_E6.md, section 4).

Both architectures are built from the registered network (src/models/ctg_cnn.py: CTGOnlyModel / CTGEncoder, used
by run_shortcut.py and run_e5.py with ENCODER = d_model 64, 1 transformer layer, 4 heads, dropout 0.3), by
subclassing it, so the convolutional front end and the head are the registered modules.

A1  TransformerPE: the registered network with fixed sinusoidal positional encoding (Vaswani et al. 2017) added to
    the front-end output before the transformer layer. Transformer layer, mean pooling and head are unchanged.
A2  BiGRUNet: the registered front end; one bidirectional GRU layer (batch_first, hidden 64 per direction); summary =
    concatenation of the last forward hidden state (after the final time step) and the last backward hidden state
    (after the first time step) = 128 features; the registered head with its input width set to 128.

Both constructors take the same arguments as CTGOnlyModel(input_channels=..., **ENCODER), so the registered training
function run_e5.train_fold_valloss can build them (see run_e6.py).
"""
from __future__ import annotations

import math

import torch
from torch import nn

from src.models.ctg_cnn import CTGOnlyModel
from src.shortcut.run_shortcut import ENCODER

MAX_INPUT_STEPS = 5400          # F2 / F5 / F5x: 90 min at 1 Hz


def front_end_steps(T: int) -> int:
    """Sequence length after the registered front end (two MaxPool1d(2); the convolutions keep the length)."""
    return (T // 2) // 2


def sinusoidal_table(n_pos: int, d_model: int) -> torch.Tensor:
    """Fixed sinusoidal positional encoding: PE[p, 2i] = sin(p / 10000^(2i/d)), PE[p, 2i+1] = cos(...)."""
    pos = torch.arange(n_pos, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(n_pos, d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def front_end(model: CTGOnlyModel, x: torch.Tensor) -> torch.Tensor:
    """Registered front end: [B, T, C] -> [B, T', D] (identical code path to CTGEncoder.forward)."""
    return model.encoder.cnn(x.transpose(1, 2)).transpose(1, 2)


def original_middle_pool(model: CTGOnlyModel, h: torch.Tensor) -> torch.Tensor:
    """Middle part plus pooling of the registered network: transformer layer, then mean over time."""
    return model.encoder.transformer(h).mean(dim=1)


class TransformerPE(CTGOnlyModel):
    """A1: the registered network with fixed sinusoidal positional encoding before the transformer layer."""

    def __init__(self, input_channels: int = 2, d_model: int = 64, max_input_steps: int = MAX_INPUT_STEPS, **kw):
        super().__init__(input_channels=input_channels, d_model=d_model, **kw)
        self.register_buffer("pe", sinusoidal_table(front_end_steps(max_input_steps), d_model), persistent=False)

    def middle_pool(self, h: torch.Tensor) -> torch.Tensor:
        if h.shape[1] > self.pe.shape[0]:
            raise ValueError(f"sequence of {h.shape[1]} steps exceeds the positional-encoding table ({self.pe.shape[0]})")
        return self.encoder.transformer(h + self.pe[: h.shape[1]]).mean(dim=1)

    def forward(self, x_ctg: torch.Tensor) -> torch.Tensor:
        z = self.middle_pool(front_end(self, x_ctg))
        return self.classifier(self.encoder.projection(z)).squeeze(-1)


class BiGRUNet(CTGOnlyModel):
    """A2: registered front end, one bidirectional GRU layer (hidden 64 per direction), registered head (input 128)."""

    HIDDEN = 64

    def __init__(self, input_channels: int = 2, d_model: int = 64, transformer_layers: int = 1, n_heads: int = 4,
                 dropout: float = 0.3):
        # transformer_layers=0: the registered encoder without its transformer layer (front end + head only)
        super().__init__(input_channels=input_channels, d_model=d_model, transformer_layers=0, n_heads=n_heads,
                         dropout=dropout)
        self.gru = nn.GRU(input_size=d_model, hidden_size=self.HIDDEN, num_layers=1, batch_first=True,
                          bidirectional=True)
        first = self.encoder.projection[0]                    # registered head: Linear(d_model, 128), ReLU, Dropout
        self.encoder.projection[0] = nn.Linear(2 * self.HIDDEN, first.out_features)   # input width set to 128

    def middle_pool(self, h: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(h)                                  # h_n: [2, B, 64]; [0] forward, [1] backward
        return torch.cat([h_n[0], h_n[1]], dim=-1)            # [B, 128]

    def forward(self, x_ctg: torch.Tensor) -> torch.Tensor:
        z = self.middle_pool(front_end(self, x_ctg))
        return self.classifier(self.encoder.projection(z)).squeeze(-1)


ARCHS = {"A1": TransformerPE, "A2": BiGRUNet}


def n_trainable(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def parameter_counts(input_channels: int = 2) -> dict:
    """Trainable parameters of the original network (E1-E5), A1 and A2, all built with the registered ENCODER."""
    return {"original": n_trainable(CTGOnlyModel(input_channels=input_channels, **ENCODER)),
            "A1": n_trainable(TransformerPE(input_channels=input_channels, **ENCODER)),
            "A2": n_trainable(BiGRUNet(input_channels=input_channels, **ENCODER))}
