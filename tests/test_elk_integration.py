"""Runs against the live stack after train_model.py + drift_detection.py.
   ES_URL=http://localhost:9200 pytest -m integration"""
import json
import os
import time
from pathlib import Path

import pytest
import requests

ES = os.getenv("ES_URL")
KB = os.getenv("KIBANA_URL")
ROOT = Path(__file__).resolve().parent.parent
pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not ES, reason="ES_URL not set (stack not running)")]


def lines(name):
    return [json.loads(l) for l in (ROOT / "logs" / name).read_text().splitlines()]


def count(index, q=None):
    requests.post(f"{ES}/{index}/_refresh")
    params = {"q": q} if q else {}
    return requests.get(f"{ES}/{index}/_count", params=params).json().get("count", 0)


@pytest.fixture(scope="module", autouse=True)
def wait_for_ingest():
    want = len(lines("training.log")) + len(lines("drift_detection.log"))
    for _ in range(60):
        if count("xg-training,xg-monitoring,xg-alerts") >= want:
            return
        time.sleep(2)
    pytest.fail("Logstash did not ship every log line within 120 s")


def test_every_log_line_is_one_document():
    assert count("xg-training") == len(lines("training.log"))
    mon = lines("drift_detection.log")
    alerts = sum(e["event_type"] in ("alert", "retrain_triggered", "promotion_decision") for e in mon)
    assert count("xg-alerts") == alerts
    assert count("xg-monitoring") == len(mon) - alerts


def test_no_parse_failures():
    assert count("xg-*", "tags:*") == 0
    r = requests.get(f"{ES}/xg-deadletter/_count")
    assert r.status_code == 404 or r.json()["count"] == 0


def test_metrics_are_mapped_as_numbers():
    m = requests.get(f"{ES}/xg-monitoring/_mapping/field/brier,psi,batch_no").json()
    props = m["xg-monitoring"]["mappings"]
    assert props["brier"]["mapping"]["brier"]["type"] == "double"
    assert props["psi"]["mapping"]["psi"]["type"] == "double"


def test_timestamp_is_event_time_not_ingest_time():
    ev = lines("training.log")[0]
    hit = requests.get(f"{ES}/xg-training/_doc/{ev['event_id']}").json()
    assert hit["_source"]["@timestamp"] == ev["@timestamp"]


def test_indices_are_green():
    health = requests.get(f"{ES}/_cluster/health/xg-*").json()
    assert health["status"] == "green"


def test_kibana_dashboard_imported():
    if not KB:
        pytest.skip("KIBANA_URL not set")
    r = requests.get(f"{KB}/api/saved_objects/dashboard/xg-monitoring")
    assert r.status_code == 200
