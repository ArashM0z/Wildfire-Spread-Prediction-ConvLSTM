"""NASA FIRMS active-fire CSV loader filtered to AB+BC band."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_firms(path: Path, confidence: int = 60) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["acq_date"])
    df = df[df["confidence"] >= confidence]
    df = df[df["latitude"].between(49.0, 60.0)]
    df = df[df["longitude"].between(-139.0, -110.0)]
    return df.reset_index(drop=True)
