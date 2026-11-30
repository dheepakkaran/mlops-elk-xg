"""Training + monitor end to end, writing to a temp folder (no ELK needed)."""
import json

import pytest

import drift_detection
import train_model


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    meta = train_model.main(["--out", str(d / "art"), "--log-file", str(d / "training.log")])
    mon = drift_detection.main(["--artifacts", str(d / "art"), "--log-file", str(d / "monitor.log"),
                                "--training-log-file", str(d / "training.log"), "--interval", "0"])
    events = [json.loads(l) for l in (d / "monitor.log").read_text().splitlines()]
    tevents = [json.loads(l) for l in (d / "training.log").read_text().splitlines()]
    return meta, mon, events, tevents


def test_calibration_beats_uncalibrated_and_is_chosen(run):
    meta, *_ = run
    assert meta["calibration"] in ("sigmoid", "isotonic")
    assert meta["holdout"]["brier"] < 0.12
    assert meta["holdout"]["roc_auc"] > 0.7


def test_every_batch_is_logged_with_numeric_metrics(run):
    _, _, events, _ = run
    batches = [e for e in events if e["event_type"] == "batch_scored"]
    assert [b["batch_no"] for b in batches] == list(range(17))
    for b in batches:
        assert isinstance(b["brier"], float) and 0 <= b["brier"] <= 1
        assert isinstance(b["n_alerts"], int)


def test_nine_feature_drift_events_per_batch(run):
    _, _, events, _ = run
    fd = [e for e in events if e["event_type"] == "feature_drift"]
    assert len(fd) == 17 * 9


def test_real_euro_drift_triggers_retraining_and_a_gate_decision(run):
    _, mon, events, tevents = run
    types = [e["event_type"] for e in events]
    assert "alert" in types and "retrain_triggered" in types
    decisions = [e for e in events if e["event_type"] == "promotion_decision"]
    assert len(decisions) == mon.retrains >= 1
    for d in decisions:
        assert d["promoted"] == (d["challenger_brier"] <= d["champion_brier"])
    # retraining runs are logged next to the first training run
    assert sum(e["event_type"] == "training_completed" for e in tevents) == 1 + mon.retrains


def test_version_numbers_never_repeat(run):
    _, _, events, _ = run
    vs = [e["challenger_version"] for e in events if e["event_type"] == "promotion_decision"]
    assert len(vs) == len(set(vs))


def test_fault_drill_raises_distance_alert(tmp_path, run):
    meta, *_ = run
    d = tmp_path
    train_model.main(["--out", str(d / "art"), "--log-file", str(d / "t.log")])
    drift_detection.main(["--artifacts", str(d / "art"), "--log-file", str(d / "m.log"),
                          "--training-log-file", str(d / "t.log"), "--interval", "0",
                          "--inject", "distance+8", "--no-retrain"])
    alerts = [json.loads(l) for l in (d / "m.log").read_text().splitlines()]
    dist = [a for a in alerts if a["event_type"] == "alert" and a.get("metric") == "distance"]
    assert len(dist) == 17   # every batch


def test_bad_inject_spec_rejected():
    import pandas as pd
    with pytest.raises(ValueError):
        drift_detection.inject(pd.DataFrame({"a": [1]}), "nonsense")
