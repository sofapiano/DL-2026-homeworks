"""Раздел 4N. Классификация текста на своем Transformer encoder.

Функции и классы:
    masked_mean_pooling - среднее скрытых состояний по настоящим токенам
                          (задание 4.1N)
    TextClassifier      - TransformerEncoder -> pooling -> Linear
                          (задание 4.1N)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from modules.transformer import TransformerEncoder


# ======================================================================
# Задание 4.1N. Masked mean pooling и TextClassifier
# ======================================================================

_VALID_POOLING = {"mean", "cls"}


def masked_mean_pooling(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Усредняет скрытые состояния только по настоящим токенам.

    Args:
        hidden_states: Тензор ``(batch_size, seq_len, d_model)``.
        attention_mask: Тензор ``(batch_size, seq_len)``, ``torch.bool``.
            ``True`` — настоящий токен, ``False`` — паддинг.

    Returns:
        Тензор ``(batch_size, d_model)``.
    """
    if hidden_states.dim() != 3:
        raise ValueError(
            f"hidden_states must be 3D (B, L, D), got shape {tuple(hidden_states.shape)}"
        )
    if attention_mask.dim() != 2:
        raise ValueError(
            f"attention_mask must be 2D (B, L), got shape {tuple(attention_mask.shape)}"
        )
    if (
        hidden_states.shape[0] != attention_mask.shape[0]
        or hidden_states.shape[1] != attention_mask.shape[1]
    ):
        raise ValueError(
            f"batch and seq dims must match: hidden_states {tuple(hidden_states.shape)}, "
            f"attention_mask {tuple(attention_mask.shape)}"
        )

    # (B, L, 1), dtype как у hidden_states
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)  # (B, D)
    counts = mask.sum(dim=1).clamp(min=1)  # (B, 1)
    return summed / counts


class TextClassifier(nn.Module):
    """TransformerEncoder -> pooling -> Linear."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 128,
        num_heads: int = 4,
        d_ff: int = 256,
        num_layers: int = 2,
        max_len: int = 128,
        dropout: float = 0.1,
        pad_idx: int = 0,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        if pooling not in _VALID_POOLING:
            raise ValueError(f"pooling must be one of {_VALID_POOLING}, got {pooling!r}")

        self.pooling = pooling
        self.pad_idx = pad_idx
        self.encoder = TransformerEncoder(
            vocab_size,
            d_model,
            num_heads,
            d_ff,
            num_layers,
            max_len,
            dropout,
            pad_idx,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = input_ids != self.pad_idx

        hidden = self.encoder(input_ids, attention_mask)  # (B, L, d_model)

        if self.pooling == "cls":
            pooled = hidden[:, 0]
        else:
            pooled = masked_mean_pooling(hidden, attention_mask)

        return self.head(self.dropout(pooled))
