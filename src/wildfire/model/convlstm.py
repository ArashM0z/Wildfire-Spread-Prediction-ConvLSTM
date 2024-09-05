"""ConvLSTM cell + multi-day fire spread network."""
from __future__ import annotations

import torch
from torch import nn


class ConvLSTMCell(nn.Module):
    """Standard ConvLSTM cell (Shi et al., 2015)."""

    def __init__(self, channels: int, hidden: int, kernel: int = 3) -> None:
        super().__init__()
        self.hidden = hidden
        self.kernel = kernel
        self.conv = nn.Conv2d(channels + hidden, hidden * 4, kernel,
                              padding=kernel // 2)

    def forward(
        self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, c = state
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = gates.chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c

    def init_state(self, batch: int, h: int, w: int,
                   device: torch.device | str = "cpu"
                   ) -> tuple[torch.Tensor, torch.Tensor]:
        zeros = torch.zeros(batch, self.hidden, h, w, device=device)
        return zeros, zeros.clone()


class FireSpreadNet(nn.Module):
    """ConvLSTM encoder + single-step head for next-day fire mask."""

    def __init__(self, in_channels: int = 7, hidden: int = 32,
                 kernel: int = 3, n_layers: int = 2):
        super().__init__()
        self.cells = nn.ModuleList()
        prev = in_channels
        for _ in range(n_layers):
            self.cells.append(ConvLSTMCell(prev, hidden, kernel))
            prev = hidden
        self.head = nn.Conv2d(hidden, 1, kernel, padding=kernel // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W) -> logits (B, 1, H, W) for the next day's mask
        B, T, _, H, W = x.shape
        states = [cell.init_state(B, H, W, device=x.device) for cell in self.cells]
        for t in range(T):
            xt = x[:, t]
            for li, cell in enumerate(self.cells):
                states[li] = cell(xt, states[li])
                xt = states[li][0]
        return self.head(states[-1][0])

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))
