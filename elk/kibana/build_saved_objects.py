"""Generate elk/kibana/xg-dashboard.ndjson (Kibana 7.17 saved objects).

The dashboard is written as code so it is reviewable and reproducible.
Charts are Vega-Lite panels: each one queries Elasticsearch directly and
follows the dashboard's time picker and filters (%context%).

Run:  python elk/kibana/build_saved_objects.py
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).with_name("xg-dashboard.ndjson")
VL = "https://vega.github.io/schema/vega-lite/v5.json"


def es_data(index: str, fields: list[str]) -> dict:
    return {
        "url": {"index": index, "%context%": True, "%timefield%": "@timestamp",
                "body": {"size": 10000, "_source": fields + ["event_type", "@timestamp"]}},
        "format": {"property": "hits.hits"},
    }


def flatten(fields: list[str], event_type: str | None) -> list[dict]:
    t = [{"calculate": f"datum._source['{f}']", "as": f} for f in fields + ["event_type"]]
    if event_type:
        t.append({"filter": f"datum.event_type == '{event_type}'"})
    return t


def line_by_batch(title: str, index: str, event_type: str, series: dict[str, str],
                  y_title: str) -> dict:
    fields = ["batch_no"] + list(series)
    return {
        "$schema": VL, "title": title, "autosize": {"type": "fit", "contains": "padding"},
        "data": es_data(index, fields),
        "transform": flatten(fields, event_type) + [
            {"fold": list(series), "as": ["key", "value"]},
            {"calculate": json.dumps(series) + "[datum.key]", "as": "series"},
            {"aggregate": [{"op": "mean", "field": "value", "as": "value"}],
             "groupby": ["batch_no", "series"]},
        ],
        "mark": {"type": "line", "point": True},
        "encoding": {
            "x": {"field": "batch_no", "type": "quantitative", "title": "Euro 2024 batch (3 matches each)",
                  "axis": {"tickMinStep": 1}},
            "y": {"field": "value", "type": "quantitative", "title": y_title},
            "color": {"field": "series", "type": "nominal", "title": None,
                      "legend": {"orient": "bottom"}},
            "strokeDash": {"condition": {"test": "indexof(datum.series, 'threshold') >= 0",
                                         "value": [6, 4]}, "value": [1, 0]},
            "tooltip": [{"field": "batch_no"}, {"field": "series"},
                        {"field": "value", "format": ".4f"}],
        },
    }


def psi_heatmap() -> dict:
    fields = ["batch_no", "feature", "psi", "threshold", "drifted"]
    return {
        "$schema": VL, "title": "Drift per feature (PSI / threshold, red = alert)",
        "autosize": {"type": "fit", "contains": "padding"},
        "data": es_data("xg-monitoring", fields),
        "transform": flatten(fields, "feature_drift") + [
            {"aggregate": [{"op": "max", "field": "psi", "as": "psi"},
                           {"op": "max", "field": "threshold", "as": "threshold"}],
             "groupby": ["batch_no", "feature"]},
            {"calculate": "datum.psi / datum.threshold", "as": "ratio"},
        ],
        "mark": "rect",
        "encoding": {
            "x": {"field": "batch_no", "type": "ordinal", "title": "batch"},
            "y": {"field": "feature", "type": "nominal", "title": None},
            "color": {"field": "ratio", "type": "quantitative", "title": "PSI / threshold",
                      "scale": {"domain": [0, 1, 3], "range": ["#e8f4ea", "#f6d58e", "#c0392b"]}},
            "tooltip": [{"field": "feature"}, {"field": "batch_no"},
                        {"field": "psi", "format": ".3f"}, {"field": "threshold", "format": ".3f"}],
        },
    }


def alerts_bar() -> dict:
    fields = ["batch_no", "alert_type"]
    return {
        "$schema": VL, "title": "Alerts per batch",
        "autosize": {"type": "fit", "contains": "padding"},
        "data": es_data("xg-alerts", fields),
        "transform": flatten(fields, "alert"),
        "mark": "bar",
        "encoding": {
            "x": {"field": "batch_no", "type": "ordinal", "title": "batch"},
            "y": {"aggregate": "count", "type": "quantitative", "title": "alerts"},
            "color": {"field": "alert_type", "type": "nominal", "title": None,
                      "legend": {"orient": "bottom"}},
        },
    }


def vega_vis(vid: str, spec: dict) -> dict:
    return {
        "id": vid, "type": "visualization",
        "attributes": {
            "title": spec["title"],
            # the panel header already shows the title, so drop it from the chart
            "visState": json.dumps({"title": spec["title"], "type": "vega", "aggs": [],
                                    "params": {"spec": json.dumps(
                                        {k: v for k, v in spec.items() if k != "title"}, indent=2)}}),
            "uiStateJSON": "{}", "description": "",
            "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps({"query": {"query": "", "language": "kuery"}, "filter": []})},
        },
        "references": [],
    }


def index_pattern(iid: str) -> dict:
    return {"id": iid, "type": "index-pattern",
            "attributes": {"title": iid, "timeFieldName": "@timestamp"}, "references": []}


def saved_search(sid: str, title: str, index: str, query: str, columns: list[str]) -> dict:
    ssj = {"query": {"query": query, "language": "kuery"}, "filter": [],
           "indexRefName": "kibanaSavedObjectMeta.searchSourceJSON.index"}
    return {
        "id": sid, "type": "search",
        "attributes": {"title": title, "columns": columns, "sort": [["@timestamp", "desc"]],
                       "description": "",
                       "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps(ssj)}},
        "references": [{"name": "kibanaSavedObjectMeta.searchSourceJSON.index",
                        "type": "index-pattern", "id": index}],
    }


def dashboard(panels: list[tuple[str, str, int, int, int, int]]) -> dict:
    pj, refs = [], []
    for i, (oid, otype, x, y, w, h) in enumerate(panels):
        ref = f"panel_{i}"
        pj.append({"version": "7.17.25", "type": otype, "panelIndex": str(i),
                   "gridData": {"x": x, "y": y, "w": w, "h": h, "i": str(i)},
                   "embeddableConfig": {"enhancements": {}}, "panelRefName": ref})
        refs.append({"name": ref, "type": otype, "id": oid})
    return {
        "id": "xg-monitoring", "type": "dashboard",
        "attributes": {
            "title": "xG model monitoring", "description":
                "World Cup 2022 xG model scored on Euro 2024: performance, calibration, drift, alerts, retraining",
            "panelsJSON": json.dumps(pj), "optionsJSON": json.dumps({"useMargins": True, "hidePanelTitles": False}),
            "timeRestore": True, "timeFrom": "now-1h", "timeTo": "now", "refreshInterval": {"pause": False, "value": 10000},
            "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps({"query": {"query": "", "language": "kuery"}, "filter": []})},
        },
        "references": refs,
    }


def build() -> list[dict]:
    objs = [index_pattern(i) for i in ("xg-monitoring", "xg-alerts", "xg-training", "xg-deadletter")]
    objs += [
        vega_vis("xg-vis-brier", line_by_batch(
            "Brier score per batch (lower is better)", "xg-monitoring", "batch_scored",
            {"brier": "our model", "statsbomb_brier": "StatsBomb xG", "brier_threshold": "alert threshold"},
            "Brier score")),
        vega_vis("xg-vis-calibration", line_by_batch(
            "Calibration: predicted xG vs actual goal rate", "xg-monitoring", "batch_scored",
            {"mean_pred": "mean predicted xG", "goal_rate": "actual goal rate"}, "probability")),
        vega_vis("xg-vis-psi", psi_heatmap()),
        vega_vis("xg-vis-alerts", alerts_bar()),
        vega_vis("xg-vis-version", line_by_batch(
            "Model version in production", "xg-monitoring", "batch_scored",
            {"model_version": "model version"}, "version")),
        saved_search("xg-search-lifecycle", "Alerts, retraining and promotion log", "xg-alerts", "",
                     ["log_level", "event_type", "message"]),
        saved_search("xg-search-training", "Training runs", "xg-training",
                     "event_type : \"training_completed\"",
                     ["model_version", "reason", "calibration", "brier", "statsbomb_brier", "roc_auc"]),
    ]
    objs.append(dashboard([
        ("xg-vis-brier", "visualization", 0, 0, 24, 14),
        ("xg-vis-calibration", "visualization", 24, 0, 24, 14),
        ("xg-vis-psi", "visualization", 0, 14, 24, 14),
        ("xg-vis-alerts", "visualization", 24, 14, 12, 14),
        ("xg-vis-version", "visualization", 36, 14, 12, 14),
        ("xg-search-lifecycle", "search", 0, 28, 30, 16),
        ("xg-search-training", "search", 30, 28, 18, 16),
    ]))
    return objs


if __name__ == "__main__":
    objs = build()
    OUT.write_text("".join(json.dumps(o, sort_keys=True) + "\n" for o in objs))
    print(f"wrote {len(objs)} saved objects to {OUT}")
