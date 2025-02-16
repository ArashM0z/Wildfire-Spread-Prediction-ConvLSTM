"""Training loop with MLflow + W&B dual logging."""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from wildfire.data.dataset import FireSpreadDataset, synthesize
from wildfire.model.convlstm import FireSpreadNet

log = logging.getLogger(__name__)

try:
    import wandb
    _WANDB = True
except ImportError:  # pragma: no cover
    _WANDB = False


@dataclass
class TrainConfig:
    in_channels: int = 7
    hidden: int = 32
    n_layers: int = 2
    kernel: int = 3
    epochs: int = 10
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-5
    val_fraction: float = 0.2
    seed: int = 20260514
    device: str = "cpu"
    pos_weight: float = 5.0
    checkpoint_dir: str = "checkpoints"
    mlflow_tracking_uri: str = "file:./mlruns"
    mlflow_experiment: str = "wildfire-spread"
    wandb_project: str = "wildfire-spread"


def _iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    p = (pred > threshold).float()
    inter = (p * target).sum().item()
    union = ((p + target) > 0).float().sum().item()
    return inter / max(union, 1.0)


def train(features: np.ndarray, target: np.ndarray, cfg: TrainConfig
          ) -> dict[str, float]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)

    n = features.shape[0]
    n_val = max(1, int(n * cfg.val_fraction))
    train_ds = FireSpreadDataset(features[:-n_val], target[:-n_val])
    val_ds = FireSpreadDataset(features[-n_val:], target[-n_val:])
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model = FireSpreadNet(in_channels=cfg.in_channels, hidden=cfg.hidden,
                          kernel=cfg.kernel, n_layers=cfg.n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    pos_w = torch.tensor([cfg.pos_weight], device=device)

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.mlflow_experiment)
    run_name = f"firenet-{int(time.time())}"
    wb = None
    if _WANDB and os.environ.get("WANDB_MODE") != "disabled":
        wb = wandb.init(project=cfg.wandb_project, name=run_name,
                        config=cfg.__dict__, reinit=True)

    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    best_path = Path(cfg.checkpoint_dir) / "best.pt"
    best_iou = -1.0

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(cfg.__dict__)
        for ep in range(cfg.epochs):
            model.train(True)
            tot_loss = 0.0
            n_seen = 0
            for x, y in train_loader:
                x = x.to(device)
                y = y.to(device)
                logits = model(x)
                loss = F.binary_cross_entropy_with_logits(
                    logits, y, pos_weight=pos_w,
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot_loss += loss.item() * x.size(0)
                n_seen += x.size(0)

            model.train(False)
            val_iou = 0.0
            n_val_seen = 0
            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(device)
                    y = y.to(device)
                    p = torch.sigmoid(model(x))
                    val_iou += _iou(p, y) * x.size(0)
                    n_val_seen += x.size(0)
            val_iou /= max(n_val_seen, 1)
            row = {"train_loss": tot_loss / max(n_seen, 1), "val_iou": val_iou}
            mlflow.log_metrics(row, step=ep)
            if wb is not None:
                wb.log(row, step=ep)
            log.info("ep=%03d train_loss=%.4f val_iou=%.4f", ep,
                     row["train_loss"], val_iou)

            if val_iou > best_iou:
                best_iou = val_iou
                torch.save(model.state_dict(), best_path)
                mlflow.log_artifact(str(best_path), artifact_path="checkpoints")

        mlflow.pytorch.log_model(model, artifact_path="model")

    if wb is not None:
        wb.finish()
    return {"best_val_iou": float(best_iou)}


def train_synthetic(cfg: TrainConfig | None = None) -> dict[str, float]:
    cfg = cfg or TrainConfig()
    f, t = synthesize(n_samples=16, n_channels=cfg.in_channels)
    return train(f, t, cfg)
