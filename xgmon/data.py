"""Shot data: load, feature list, and splits.

World Cup 2022 = the data the model is trained on (reference).
Euro 2024      = "production" traffic that arrives later, match by match.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "shots.csv"

CONTINUOUS = ["distance", "angle"]
BINARY = ["is_header", "first_time", "under_pressure", "one_on_one",
          "from_free_kick", "from_counter", "from_set_piece"]
FEATURES = CONTINUOUS + BINARY
TARGET = "is_goal"
TRAIN_TOURNAMENT = "FIFA World Cup 2022"
SERVE_TOURNAMENT = "UEFA Euro 2024"


def load_shots(path: str | Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = set(FEATURES + [TARGET, "match_id", "tournament", "minute", "statsbomb_xg"])
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"shots file is missing columns: {sorted(missing)}")
    return df


def split_by_match(df: pd.DataFrame, frac: float, seed: int = 42):
    """Put `frac` of the matches in the second frame. A match is never on both
    sides, so shots from one game cannot leak between train and test."""
    matches = np.sort(df["match_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(matches)
    n = max(1, int(round(len(matches) * frac)))
    second = df["match_id"].isin(matches[:n])
    return df[~second].reset_index(drop=True), df[second].reset_index(drop=True)


def reference_and_serving(df: pd.DataFrame):
    wc = df[df["tournament"] == TRAIN_TOURNAMENT]
    euro = df[df["tournament"] == SERVE_TOURNAMENT]
    if wc.empty or euro.empty:
        raise ValueError("need both World Cup 2022 and Euro 2024 shots")
    return wc.reset_index(drop=True), euro.reset_index(drop=True)


def match_batches(df: pd.DataFrame, matches_per_batch: int):
    """Yield production batches in kick-off order (match_id is increasing with
    date in StatsBomb open data), `matches_per_batch` games at a time."""
    ids = np.sort(df["match_id"].unique())
    for i in range(0, len(ids), matches_per_batch):
        chunk = ids[i:i + matches_per_batch]
        yield [int(m) for m in chunk], df[df["match_id"].isin(chunk)].reset_index(drop=True)
