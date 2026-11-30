"""Production monitor: score Euro 2024 matches batch by batch with the model
trained on World Cup 2022, detect drift, alert, and trigger retraining.

Changes from the starter:
- real drift detection (xgmon/drift.py) instead of injecting drift into 5% of
  rows and logging those rows as "detected"
- the starter generated every batch with make_classification(random_state=
  randint(...)), i.e. a brand-new random problem each minute, so the F1 it
  logged was noise around 0.5. Batches here are real matches in kick-off
  order, with real labels (goal or not) that arrive after the match
- performance monitoring with calibrated thresholds: Brier score and
  calibration gap (mean predicted xG - actual goal rate) per batch
- alerts are their own events (index xg-alerts), not grep-able log text
- retraining trigger: alerts in 2 of the last 3 batches -> train a challenger
  on World Cup + the Euro matches seen so far -> promotion gate (challenger
  must beat the champion on the newest matches neither was trained on)
- optional fault drill (--inject) to prove an alert fires when data shifts
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections import deque
from pathlib import Path

import joblib
import pandas as pd

from xgmon.data import (BINARY, CONTINUOUS, FEATURES, ROOT, TARGET, load_shots,
                        match_batches, reference_and_serving, split_by_match)
from xgmon.drift import DriftDetector
from xgmon.jsonlog import emit, get_logger
from xgmon.model import metrics_for

import train_model

DEFAULT_LOG = ROOT / "logs" / "drift_detection.log"


def load_champion(art: Path):
    version = json.loads((art / "current.json").read_text())["model_version"]
    meta = json.loads((art / f"model_v{version}.json").read_text())
    model = joblib.load(art / f"model_v{version}.joblib")
    return model, meta


def inject(batch: pd.DataFrame, spec: str) -> pd.DataFrame:
    """Fault drill. 'distance+8' shifts every shot 8 yards further out;
    'under_pressure=1' tags every shot as under pressure."""
    b = batch.copy()
    if "+" in spec:
        col, val = spec.split("+")
        b[col] = b[col] + float(val)
    elif "=" in spec:
        col, val = spec.split("=")
        b[col] = float(val)
    else:
        raise ValueError(f"bad --inject spec {spec!r}")
    return b


class Monitor:
    def __init__(self, art: Path, logger: logging.Logger, retrain: bool = True,
                 window: int = 3, need: int = 2, cooldown: int = 3,
                 training_logger: logging.Logger | None = None):
        self.art, self.log, self.retrain_enabled = art, logger, retrain
        self.train_log = training_logger or logger
        self.model, self.meta = load_champion(art)
        self.reference = pd.read_csv(art / "reference_features.csv")
        self.detector = DriftDetector(self.reference, CONTINUOUS, BINARY,
                                      dict(self.meta["drift_thresholds"]))
        self.recent = deque(maxlen=window)
        self.need, self.cooldown = need, cooldown
        self.since_retrain = cooldown
        self.seen: list[pd.DataFrame] = []
        self.retrains = 0
        self.next_version = self.version + 1  # rejected challengers still use up a number

    @property
    def version(self) -> int:
        return int(self.meta["model_version"])

    def process(self, batch_no: int, match_ids: list[int], batch: pd.DataFrame) -> dict:
        v = self.version
        p = self.model.predict_proba(batch[FEATURES].values)[:, 1]
        perf = metrics_for(batch[TARGET].values, p)
        sb = metrics_for(batch[TARGET].values, batch["statsbomb_xg"].values)
        drift = self.detector.check(batch)
        thr = self.meta["performance_thresholds"]

        common = dict(batch_no=batch_no, model_version=v, match_ids=match_ids)
        for f, s in drift.items():
            emit(self.log, logging.WARNING if s["drifted"] else logging.INFO, "feature_drift",
                 f"{f}: PSI {s['psi']:.3f} (threshold {s['threshold']:.3f})",
                 feature=f, feature_kind="binary" if f in BINARY else "continuous", **s, **common)

        alerts = []
        for f, s in drift.items():
            if s["drifted"]:
                alerts.append(("data_drift", f, s["psi"], s["threshold"]))
        if perf["brier"] > thr["brier"]:
            alerts.append(("performance", "brier", perf["brier"], thr["brier"]))
        if abs(perf["calibration_gap"]) > thr["abs_calibration_gap"]:
            alerts.append(("calibration", "calibration_gap", perf["calibration_gap"],
                           thr["abs_calibration_gap"]))
        for kind, metric, value, threshold in alerts:
            emit(self.log, logging.WARNING, "alert",
                 f"ALERT {kind}: {metric}={value:.4f} > {threshold:.4f} in batch {batch_no}",
                 alert_type=kind, metric=metric, value=value, threshold=threshold, **common)

        drifted = [f for f, s in drift.items() if s["drifted"]]
        emit(self.log, logging.WARNING if alerts else logging.INFO, "batch_scored",
             f"batch {batch_no}: {len(batch)} shots, brier {perf['brier']:.4f}, "
             f"{len(alerts)} alert(s)",
             n_shots=len(batch), n_goals=int(batch[TARGET].sum()), n_alerts=len(alerts),
             drifted_features=drifted, max_psi=max(s["psi"] for s in drift.values()),
             statsbomb_brier=sb["brier"], brier_threshold=thr["brier"],
             gap_threshold=thr["abs_calibration_gap"], **perf, **common)

        self.seen.append(batch)
        self.recent.append(bool(alerts))
        self.since_retrain += 1
        if (self.retrain_enabled and sum(self.recent) >= self.need
                and self.since_retrain >= self.cooldown and len(self.seen) >= 2):
            self.retrain(batch_no)
        return {"perf": perf, "alerts": alerts, "drift": drift}

    def retrain(self, batch_no: int) -> None:
        """Challenger = World Cup train matches + Euro batches seen so far,
        except the newest batch, which is kept as an unseen test set for the
        promotion gate (champion vs challenger on the same rows)."""
        emit(self.log, logging.WARNING, "retrain_triggered",
             f"retraining triggered after batch {batch_no}: alerts in "
             f"{sum(self.recent)} of last {len(self.recent)} batches",
             batch_no=batch_no, model_version=self.version, alert_batches=sum(self.recent))
        wc, _ = reference_and_serving(load_shots())
        wc_train, wc_holdout = split_by_match(wc, frac=0.2)
        new_prod = pd.concat(self.seen[:-1], ignore_index=True)
        gate_set = self.seen[-1]
        challenger_train = pd.concat([wc_train, new_prod], ignore_index=True)
        challenger_holdout = pd.concat([wc_holdout, gate_set], ignore_index=True)
        new_version = self.next_version
        self.next_version += 1
        cand_dir = self.art / "candidates"
        meta = train_model.train(challenger_train, challenger_holdout,
                                 reference=challenger_train, version=new_version,
                                 batch_size=int(self.meta["batch_size"]), logger=self.train_log,
                                 reason=f"drift alerts up to batch {batch_no}",
                                 out_dir=cand_dir, extra_rows=len(new_prod))
        challenger = joblib.load(cand_dir / f"model_v{new_version}.joblib")
        y = gate_set[TARGET].values
        champ = metrics_for(y, self.model.predict_proba(gate_set[FEATURES].values)[:, 1])
        chall = metrics_for(y, challenger.predict_proba(gate_set[FEATURES].values)[:, 1])
        promote = chall["brier"] <= champ["brier"]
        emit(self.log, logging.INFO, "promotion_decision",
             f"model v{new_version} {'PROMOTED' if promote else 'REJECTED'}: brier "
             f"{chall['brier']:.4f} vs champion v{self.version} {champ['brier']:.4f} on newest batch",
             batch_no=batch_no, champion_version=self.version, challenger_version=new_version,
             champion_brier=champ["brier"], challenger_brier=chall["brier"], promoted=promote)
        if promote:
            for ext in ("joblib", "json"):
                (cand_dir / f"model_v{new_version}.{ext}").replace(self.art / f"model_v{new_version}.{ext}")
            (cand_dir / "reference_features.csv").replace(self.art / "reference_features.csv")
            (self.art / "current.json").write_text(json.dumps({"model_version": new_version}))
            self.model, self.meta = load_champion(self.art)
            self.reference = pd.read_csv(self.art / "reference_features.csv")
            self.detector = DriftDetector(self.reference, CONTINUOUS, BINARY,
                                          dict(self.meta["drift_thresholds"]))
        self.retrains += 1
        self.recent.clear()
        self.since_retrain = 0


def main(argv=None) -> Monitor:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifacts", default=str(ROOT / "artifacts"))
    ap.add_argument("--log-file", default=str(DEFAULT_LOG))
    ap.add_argument("--training-log-file", default=str(train_model.DEFAULT_LOG),
                    help="retraining runs are logged here, next to the first training run")
    ap.add_argument("--batch-matches", type=int, default=3)
    ap.add_argument("--interval", type=float, default=2.0,
                    help="seconds between batches (starter: 60). 0 = as fast as possible")
    ap.add_argument("--inject", default=None, help="fault drill, e.g. distance+8 or under_pressure=1")
    ap.add_argument("--inject-from", type=int, default=0, help="first batch number to inject into")
    ap.add_argument("--no-retrain", action="store_true")
    a = ap.parse_args(argv)

    logger = get_logger("monitor", a.log_file)
    mon = Monitor(Path(a.artifacts), logger, retrain=not a.no_retrain,
                  training_logger=get_logger("training", a.training_log_file))
    _, euro = reference_and_serving(load_shots())
    emit(logger, logging.INFO, "monitor_started",
         f"monitoring Euro 2024 with model v{mon.version}", model_version=mon.version,
         batch_matches=a.batch_matches, inject=a.inject, inject_from=a.inject_from)
    for i, (ids, batch) in enumerate(match_batches(euro, a.batch_matches)):
        if a.inject and i >= a.inject_from:
            batch = inject(batch, a.inject)
        mon.process(i, ids, batch)
        if a.interval:
            time.sleep(a.interval)
    emit(logger, logging.INFO, "monitor_finished", "monitor finished",
         model_version=mon.version, retrains=mon.retrains)
    return mon


if __name__ == "__main__":
    main()
