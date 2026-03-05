# Wildfire Spread Prediction — ConvLSTM

Next-day fire-perimeter prediction over a configurable bounding box. Stack:
NASA FIRMS active-fire detections (label channel), ERA5 reanalysis weather
(wind, temperature, RH, precipitation), terrain (slope, aspect, fuel) —
fed as a `(B, T, C, H, W)` tensor into a multi-layer ConvLSTM.

## What's in the box

- `ConvLSTMCell` and `FireSpreadNet`: configurable number of stacked
  ConvLSTM layers + a Conv2d head producing logits over the next-day mask.
- FIRMS CSV loader with bounding-box and confidence-threshold filtering.
- `FireSpreadDataset`: (N, T, C, H, W) tensor → next-day (H, W) mask.
- BCE-with-logits loss with configurable positive-class weight to handle
  the heavy class imbalance (fire pixels are typically < 1% of the scene).
- IoU-based validation, MLflow + W&B logging, best-checkpoint persistence.

## Quickstart

```bash
pip install -e ".[dev]"
WANDB_MODE=disabled make demo   # synthetic 16x16 grid, 2 epochs
wildfire-train --config configs/default.yaml \
               --features data/features.npz --target data/targets.npz
```

## References

- Shi et al. (2015), *Convolutional LSTM Network: A Machine Learning
  Approach for Precipitation Nowcasting*.
- Huot et al. (2022), *Next Day Wildfire Spread: A Machine Learning
  Dataset to Predict Wildfire Spreading From Remote-Sensing Data*.
- NASA FIRMS active-fire product:
  https://firms.modaps.eosdis.nasa.gov/

## Layout

```
src/wildfire/
├── data/firms.py       # FIRMS CSV loader with bbox + confidence filter
├── data/dataset.py     # (N, T, C, H, W) tensor + synthetic fixture
├── model/convlstm.py   # ConvLSTMCell + FireSpreadNet
├── train.py            # AdamW + BCE-pos-weight + IoU val + MLflow + W&B
└── cli.py              # wildfire-train entrypoint
configs/                # default.yaml
tests/                  # cell shapes, FIRMS filter, dataset, smoke train
```
