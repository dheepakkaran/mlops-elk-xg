"""Static checks on the ELK config files (no containers needed)."""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_compose_services_wait_for_health():
    c = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    assert c["logstash"]["depends_on"]["setup"]["condition"] == "service_completed_successfully"
    assert c["setup"]["depends_on"]["elasticsearch"]["condition"] == "service_healthy"
    assert c["kibana-setup"]["depends_on"]["kibana"]["condition"] == "service_healthy"
    for s in ("elasticsearch", "logstash", "kibana"):
        assert "healthcheck" in c[s]
        for p in c[s].get("ports", []):
            assert p.startswith("127.0.0.1:"), f"{s} port {p} open to the network"
    assert "ELASTICSEARCH_HOSTS" in c["kibana"]["environment"]
    assert c["metricbeat"]["profiles"] == ["infra"]


def test_index_template_maps_every_metric_as_number():
    t = json.loads((ROOT / "elk/setup/index-template.json").read_text())
    props = t["template"]["mappings"]["properties"]
    for f in ("brier", "psi", "threshold", "value", "calibration_gap", "statsbomb_brier"):
        assert props[f]["type"] == "double"
    assert t["template"]["settings"]["number_of_replicas"] == 0


def test_logstash_pipeline_is_idempotent_and_keeps_bad_lines():
    conf = (ROOT / "logstash/pipeline/xg.conf").read_text()
    assert "codec => json" in conf
    assert 'document_id => "%{event_id}"' in conf
    assert "/dev/null" not in conf.split("#")[-1]
    assert "xg-deadletter" in conf
    assert "grok" not in "".join(l for l in conf.splitlines() if not l.strip().startswith("#"))


def test_dashboard_ndjson_is_up_to_date():
    import importlib.util
    spec = importlib.util.spec_from_file_location("b", ROOT / "elk/kibana/build_saved_objects.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    built = "".join(json.dumps(o, sort_keys=True) + "\n" for o in b.build())
    assert built == (ROOT / "elk/kibana/xg-dashboard.ndjson").read_text()
    ids = {json.loads(l)["id"] for l in built.splitlines()}
    assert "xg-monitoring" in ids
