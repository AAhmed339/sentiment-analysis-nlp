"""Embedding -> LSTM -> Linear sentiment classifier written in plain PyTorch."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class LSTMSentiment(nn.Module):
    """Unidirectional LSTM that classifies from the hidden state of the last *real* token.

    The original notebook took ``h[-1]`` after the LSTM had also read the padding,
    so short sentences were summarised by pad tokens. Packing the sequences fixes
    that: the result no longer depends on how much padding a batch carries.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.config = {
            "vocab_size": vocab_size,
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes,
            "dropout": dropout,
            "pad_idx": pad_idx,
        }

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(x, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.fc(self.dropout(h[-1]))

    @torch.no_grad()
    def prefix_probabilities(self, input_ids: torch.Tensor) -> torch.Tensor:
        """P(positive) after each token of a single unpadded sequence, shape [T].

        Because the LSTM reads left to right, step t is exactly the model's verdict
        on the first t tokens. The browser demo draws this as a sentiment trajectory.
        """
        self.eval()
        out, _ = self.lstm(self.embedding(input_ids.unsqueeze(0)))
        return torch.softmax(self.fc(out[0]), dim=-1)[:, 1]
