import json
import logging

import numpy as np

from xgmon.jsonlog import emit, get_logger


def test_each_event_is_one_json_line_with_numbers_as_numbers(tmp_path):
    log = get_logger("t1", tmp_path / "x.log")
    emit(log, logging.INFO, "batch_scored", "msg\nwith newline",
         brier=np.float64(0.12), batch_no=np.int64(3), arr=np.array([1.0, 2.0]),
         missing=float("nan"))
    lines = (tmp_path / "x.log").read_text().splitlines()
    assert len(lines) == 1
    doc = json.loads(lines[0])
    assert doc["event_type"] == "batch_scored"
    assert isinstance(doc["brier"], float) and doc["brier"] == 0.12
    assert isinstance(doc["batch_no"], int)
    assert doc["arr"] == [1.0, 2.0]
    assert doc["missing"] is None          # NaN is not valid JSON
    assert doc["@timestamp"].endswith("Z")
    for key in ("event_id", "service", "log_level", "message", "schema_version"):
        assert key in doc


def test_event_ids_are_unique(tmp_path):
    log = get_logger("t2", tmp_path / "y.log")
    for _ in range(50):
        emit(log, logging.INFO, "x", "m")
    ids = [json.loads(l)["event_id"] for l in (tmp_path / "y.log").read_text().splitlines()]
    assert len(set(ids)) == 50
