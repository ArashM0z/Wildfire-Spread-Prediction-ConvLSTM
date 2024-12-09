import io

import pandas as pd
import pytest
import torch

from wildfire.data.dataset import FireSpreadDataset, synthesize
from wildfire.data.firms import BBox, load_firms


def test_synthesize_shapes_match_args():
    f, t = synthesize(n_samples=5, n_steps=3, n_channels=4, size=8)
    assert f.shape == (5, 3, 4, 8, 8)
    assert t.shape == (5, 8, 8)


def test_dataset_getitem_returns_tensors():
    f, t = synthesize(n_samples=2, n_steps=2, n_channels=3, size=4)
    ds = FireSpreadDataset(f, t)
    x, y = ds[0]
    assert x.shape == (2, 3, 4, 4)
    assert y.shape == (1, 4, 4)


def test_dataset_mismatched_lengths_raise():
    f, _ = synthesize(n_samples=4)
    _, t = synthesize(n_samples=3)
    with pytest.raises(ValueError):
        FireSpreadDataset(f, t)


def test_load_firms_filters_by_bbox_and_confidence(tmp_path):
    csv = io.StringIO(
        "acq_date,latitude,longitude,confidence\n"
        "2024-06-01,51.0,-114.0,80\n"  # keep
        "2024-06-01,51.0,-114.0,40\n"  # drop (low confidence)
        "2024-06-01,30.0,-114.0,90\n"  # drop (outside bbox)
    )
    path = tmp_path / "firms.csv"
    path.write_text(csv.getvalue())
    df = load_firms(path, confidence=60)
    assert len(df) == 1
    assert df["confidence"].iloc[0] == 80


def test_load_firms_missing_confidence_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({
        "acq_date": ["2024-01-01"], "latitude": [50.0], "longitude": [-115.0],
    }).to_csv(path, index=False)
    with pytest.raises(KeyError):
        load_firms(path)
