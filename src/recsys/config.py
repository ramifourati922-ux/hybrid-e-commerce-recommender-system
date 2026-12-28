"""Central configuration: paths, time windows and every seeded knob of the pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("RECSYS_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
MODEL_CACHE = DATA / "models"

SEED = 42
DAY = 86_400  # seconds


@dataclass(frozen=True)
class DataConfig:
    category: str = "Video_Games"
    start: str = "2016-01-01"  # interactions before this are dropped
    val_start: str = "2022-07-01"
    test_start: str = "2022-12-01"
    test_end: str = "2023-05-01"
    min_rating: float = 4.0  # a rating >= 4 is a positive (relevant) interaction
    k_core: int = 5  # applied to the *training period only*, for fitting CF models


DATA_CFG = DataConfig()

KS = (10, 20)
N_CANDIDATES = 200  # per generator
PROFILE_HALF_LIFE_DAYS = 180.0
TREND_WINDOW_DAYS = 30
TREND_HALF_LIFE_DAYS = 14.0
