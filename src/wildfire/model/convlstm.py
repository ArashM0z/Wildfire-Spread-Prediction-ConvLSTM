"""ConvLSTM cell."""

from __future__ import annotations

import torch
from torch import nn


class ConvLSTMCell(nn.Module):
    def __init__(self, channels: int, hidden: int, kernel: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels + hidden, hidden * 4, kernel, padding=kernel // 2)
        self.hidden = hidden

    def forward(
        self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, cstate = state
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = gates.chunk(4, dim=1)
        cstate = torch.sigmoid(f) * cstate + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(cstate)
        return h, cstate
