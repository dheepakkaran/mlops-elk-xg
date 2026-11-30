"""Train the xG model and write structured training logs for ELK.

Changes from the starter (which retrained an Iris model every 2 minutes for
20 minutes with random hyperparameters and random label noise):
- trains once per call on real data (World Cup 2022 shots, split by match),
  so every logged number means something and a run is reproducible (seed)
- random hyperparameter combos that sklearn rejects (e.g. elasticnet +
  liblinear) are gone: in the starter those failures hit `continue` before
  `time.sleep`, so the loop retried in a tight spin
- probabilities are calibrated (sigmoid vs isotonic, picked by Brier)
- logs are JSON lines with numeric fields (see xgmon/jsonlog.py)
- writes the monitoring reference: drift thresholds and performance
  thresholds calibrated on clean held-out batches (artifacts/reference.json)
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from xgmon.data import (BINARY, CONTINUOUS, FEATURES, ROOT, TARGET, load_shots,
                        reference_and_serving, split_by_match)
from xgmon.drift import DriftDetector, clean_batches_from
from xgmon.jsonlog import emit, get_logger
from xgmon.model import fit_candidates, metrics_for, pick_best

ARTIFACTS = ROOT / "artifacts"
DEFAULT_LOG = ROOT / "logs" / "training.log"


def performance_thresholds(model, holdout: pd.DataFrame, batch_size: int,
                           n: int = 300, q: float = 0.99, seed: int = 1) -> dict[str, float]:
    """How bad can Brier / calibration gap get on a *clean* batch of this size
    just by chance? 99th percentile over bootstrapped held-out batches."""
    rng = np.random.default_rng(seed)
    p_all = model.predict_proba(holdout[FEATURES].values)[:, 1]
    y_all = holdout[TARGET].values
    briers, gaps = [], []
    for _ in range(n):
        idx = rng.integers(0, len(holdout), batch_size)
        m = metrics_for(y_all[idx], p_all[idx])
        briers.append(m["brier"])
        gaps.append(abs(m["calibration_gap"]))
    return {"brier": float(np.quantile(briers, q)), "abs_calibration_gap": float(np.quantile(gaps, q))}


def train(train_df: pd.DataFrame, holdout: pd.DataFrame, reference: pd.DataFrame,
          version: int, batch_size: int, logger: logging.Logger, reason: str,
          out_dir: Path = ARTIFACTS, extra_rows: int = 0) -> dict:
    run_id = str(uuid.uuid4())[:8]
    t0 = time.perf_counter()
    emit(logger, logging.INFO, "training_started", f"training model v{version} ({reason})",
         run_id=run_id, model_version=version, reason=reason,
         n_train=len(train_df), n_holdout=len(holdout), n_extra_production_rows=extra_rows)
    try:
        candidates = fit_candidates(train_df)
    except Exception:
        emit(logger, logging.ERROR, "training_failed", "training failed", run_id=run_id,
             model_version=version)
        raise
    best_name, best, scored = pick_best(candidates, holdout)
    for name, m in scored.items():
        emit(logger, logging.INFO, "candidate_scored", f"{name}: brier {m['brier']:.4f}",
             run_id=run_id, model_version=version, candidate=name, chosen=(name == best_name), **m)

    sb = metrics_for(holdout[TARGET].values, holdout["statsbomb_xg"].values)
    det = DriftDetector(reference[FEATURES], CONTINUOUS, BINARY)
    drift_thr = det.calibrate(clean_batches_from(reference, batch_size))
    perf_thr = performance_thresholds(best, holdout, batch_size)

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, out_dir / f"model_v{version}.joblib")
    meta = {
        "model_version": version, "run_id": run_id, "calibration": best_name,
        "holdout": scored[best_name], "statsbomb_holdout": sb,
        "batch_size": batch_size, "drift_thresholds": drift_thr,
        "performance_thresholds": perf_thr, "features": FEATURES,
    }
    (out_dir / f"model_v{version}.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "current.json").write_text(json.dumps({"model_version": version}))
    reference[FEATURES].to_csv(out_dir / "reference_features.csv", index=False)

    emit(logger, logging.INFO, "training_completed",
         f"model v{version} trained: {best_name}, holdout brier {scored[best_name]['brier']:.4f} "
         f"(StatsBomb {sb['brier']:.4f})",
         run_id=run_id, model_version=version, calibration=best_name, reason=reason,
         duration_s=round(time.perf_counter() - t0, 3),
         statsbomb_brier=sb["brier"], **scored[best_name],
         brier_threshold=perf_thr["brier"], gap_threshold=perf_thr["abs_calibration_gap"],
         drift_thresholds=drift_thr)
    return meta


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(ROOT / "data" / "shots.csv"))
    ap.add_argument("--log-file", default=str(DEFAULT_LOG))
    ap.add_argument("--out", default=str(ARTIFACTS))
    ap.add_argument("--batch-matches", type=int, default=3,
                    help="matches per production batch (sets the batch size used to calibrate thresholds)")
    a = ap.parse_args(argv)

    logger = get_logger("training", a.log_file)
    wc, euro = reference_and_serving(load_shots(a.data))
    train_df, holdout = split_by_match(wc, frac=0.2)
    shots_per_match = len(euro) / euro["match_id"].nunique()
    batch_size = int(round(shots_per_match * a.batch_matches))
    return train(train_df, holdout, train_df, version=1, batch_size=batch_size,
                 logger=logger, reason="initial", out_dir=Path(a.out))


if __name__ == "__main__":
    meta = main()
    print(json.dumps({k: meta[k] for k in ("model_version", "calibration", "holdout", "statsbomb_holdout")}, indent=2))
