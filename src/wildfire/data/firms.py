"""NASA FIRMS active-fire CSV loader filtered to a configurable bbox."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class BBox:
    south: float
    north: float
    west: float
    east: float


CANADIAN_PRAIRIES = BBox(south=49.0, north=60.0, west=-139.0, east=-110.0)


def load_firms(path: str | Path, confidence: int = 60,
               bbox: BBox = CANADIAN_PRAIRIES) -> pd.DataFrame:
    """Load FIRMS CSV, filter by confidence and bounding box."""
    df = pd.read_csv(path, parse_dates=["acq_date"])
    if "confidence" not in df.columns:
        raise KeyError("FIRMS export missing 'confidence' column")
    df = df[df["confidence"] >= confidence]
    df = df[df["latitude"].between(bbox.south, bbox.north)]
    df = df[df["longitude"].between(bbox.west, bbox.east)]
    return df.reset_index(drop=True)
