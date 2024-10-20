"""(T, C, H, W) fire-spread dataset with synthetic fixture."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class FireSpreadDataset(Dataset):
    """Wraps a numpy array (N, T, C, H, W) + a target mask (N, H, W)."""

    def __init__(self, features: np.ndarray, target_masks: np.ndarray):
        if features.ndim != 5:
            raise ValueError("features must be (N, T, C, H, W)")
        if target_masks.ndim != 3:
            raise ValueError("target_masks must be (N, H, W)")
        if features.shape[0] != target_masks.shape[0]:
            raise ValueError("N mismatch between features and target_masks")
        self.features = features.astype(np.float32)
        self.target_masks = target_masks.astype(np.float32)

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.features[i]),
            torch.from_numpy(self.target_masks[i]).unsqueeze(0),
        )


def synthesize(n_samples: int = 16, n_steps: int = 4, n_channels: int = 7,
               size: int = 16, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    features = rng.normal(0.0, 1.0, size=(n_samples, n_steps, n_channels,
                                          size, size)).astype(np.float32)
    # next-day target: a noisy mask correlated with the latest fire channel
    last_fire = features[:, -1, 0]
    target = (last_fire + rng.normal(0.0, 0.3, last_fire.shape)) > 0.5
    return features, target.astype(np.float32)
