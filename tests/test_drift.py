import numpy as np
import pandas as pd
import pytest

from xgmon.data import BINARY, CONTINUOUS, FEATURES, load_shots, reference_and_serving, split_by_match
from xgmon.drift import PSI_FLOOR, DriftDetector, clean_batches_from, psi


def test_psi_is_zero_for_identical_and_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, ref) == pytest.approx(0, abs=1e-9)
    small = psi(ref, ref + 0.1)
    big = psi(ref, ref + 1.0)
    assert 0 < small < 0.1 < big


def test_binary_psi_matches_formula():
    ref = np.array([0] * 80 + [1] * 20)
    cur = np.array([0] * 70 + [1] * 30)
    expected = (0.7 - 0.8) * np.log(0.7 / 0.8) + (0.3 - 0.2) * np.log(0.3 / 0.2)
    assert psi(ref, cur, binary=True) == pytest.approx(expected)


def test_psi_rejects_empty():
    with pytest.raises(ValueError):
        psi(np.array([]), np.array([1.0]))


@pytest.fixture(scope="module")
def detector():
    wc, _ = reference_and_serving(load_shots())
    train, _ = split_by_match(wc, 0.2)
    det = DriftDetector(train[FEATURES], CONTINUOUS, BINARY)
    det.calibrate(clean_batches_from(train, 75))
    return det, train


def test_thresholds_never_below_floor(detector):
    det, _ = detector
    assert set(det.thresholds) == set(FEATURES)
    assert all(t >= PSI_FLOOR for t in det.thresholds.values())


def test_clean_batches_rarely_alert(detector):
    det, train = detector
    fresh = clean_batches_from(train, 75, n=200, seed=123)
    alerts = sum(any(s["drifted"] for s in det.check(b).values()) for b in fresh)
    assert alerts / len(fresh) < 0.10   # 9 features x ~1% each


def test_shifted_distance_is_caught(detector):
    det, train = detector
    batch = train.sample(75, random_state=1).copy()
    batch["distance"] += 8
    assert det.check(batch)["distance"]["drifted"]


def test_real_under_pressure_skew_in_euro_is_caught(detector):
    det, _ = detector
    _, euro = reference_and_serving(load_shots())
    res = det.check(euro)
    assert res["under_pressure"]["drifted"]
    assert res["under_pressure"]["cur_mean"] > res["under_pressure"]["ref_mean"] + 0.1


def test_check_requires_thresholds():
    det = DriftDetector(pd.DataFrame({"a": [1.0, 2.0]}), ["a"], [])
    with pytest.raises(RuntimeError):
        det.check(pd.DataFrame({"a": [1.0]}))


def test_calibrate_needs_enough_batches(detector):
    det, train = detector
    with pytest.raises(ValueError):
        DriftDetector(train[FEATURES], CONTINUOUS, BINARY).calibrate([train.head(10)] * 5)
