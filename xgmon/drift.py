"""Real drift detection: compare a production batch with the training data.

The starter's "drift detection" did not detect anything: it changed 5% of the
rows itself at random and then logged "drift detected" for exactly those rows,
so the alert count was always 5% no matter what the data looked like.

Here:
- continuous features (distance, angle): Population Stability Index (PSI) on
  10 quantile bins of the training data, plus a two-sample KS test
- binary features: PSI on the two values (0/1)
- thresholds are not guessed: they are calibrated on clean batches cut from
  held-out World Cup matches (data from the same distribution as training),
  so a clean batch only alerts ~1% of the time
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-4
PSI_FLOOR = 0.10  # never alert below the usual "no real change" PSI level


def _bin_edges(ref: np.ndarray, bins: int = 10) -> np.ndarray:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def psi(ref: np.ndarray, cur: np.ndarray, binary: bool = False, bins: int = 10) -> float:
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("psi needs non-empty samples")
    if binary:
        r = np.array([np.mean(ref == 0), np.mean(ref == 1)])
        c = np.array([np.mean(cur == 0), np.mean(cur == 1)])
    else:
        edges = _bin_edges(ref, bins)
        r = np.histogram(ref, edges)[0] / len(ref)
        c = np.histogram(cur, edges)[0] / len(cur)
    r = np.clip(r, EPS, None)
    c = np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


@dataclass
class DriftDetector:
    reference: pd.DataFrame
    continuous: list[str]
    binary: list[str]
    thresholds: dict[str, float] = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        return self.continuous + self.binary

    def scores(self, batch: pd.DataFrame) -> dict[str, dict]:
        out = {}
        for f in self.features:
            is_bin = f in self.binary
            s = {"psi": psi(self.reference[f].values, batch[f].values, binary=is_bin),
                 "ref_mean": float(self.reference[f].mean()),
                 "cur_mean": float(batch[f].mean())}
            if not is_bin:
                s["ks_pvalue"] = float(stats.ks_2samp(self.reference[f], batch[f]).pvalue)
            out[f] = s
        return out

    def calibrate(self, clean_batches: list[pd.DataFrame], quantile: float = 0.99) -> dict[str, float]:
        """Threshold per feature = 99th percentile of PSI over clean batches
        (never below PSI_FLOOR)."""
        if len(clean_batches) < 20:
            raise ValueError("need at least 20 clean batches to calibrate")
        for f in self.features:
            vals = [psi(self.reference[f].values, b[f].values, binary=f in self.binary)
                    for b in clean_batches]
            self.thresholds[f] = max(PSI_FLOOR, float(np.quantile(vals, quantile)))
        return dict(self.thresholds)

    def check(self, batch: pd.DataFrame) -> dict[str, dict]:
        if not self.thresholds:
            raise RuntimeError("calibrate() or load thresholds before check()")
        res = self.scores(batch)
        for f, s in res.items():
            s["threshold"] = self.thresholds[f]
            s["drifted"] = bool(s["psi"] > self.thresholds[f])
        return res


def clean_batches_from(df: pd.DataFrame, batch_size: int, n: int = 200, seed: int = 0) -> list[pd.DataFrame]:
    """Bootstrap `n` same-size batches from data of the training distribution."""
    rng = np.random.default_rng(seed)
    return [df.iloc[rng.integers(0, len(df), batch_size)] for _ in range(n)]
