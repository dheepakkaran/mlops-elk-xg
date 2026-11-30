# What the starter actually did (measured, 2026-11-29)

I ran the untouched starter (`ELK_Labs/ELK_Docker`, first commit of this repo) with
Elasticsearch, Logstash and Kibana 7.17.25 (7.16.2 → 7.17.25 only, to match the
images I use), started `train_model.py` and `drift_detection.py` for one cycle each,
and read back what reached Elasticsearch.

| # | What I saw | Why it happens | Fixed in |
|---|---|---|---|
| 1 | **32 / 32 documents tagged `_jsonparsefailure`** | Python writes plain text (`2026-11-29 22:51:05,265 - INFO - F1 Score: 0.66`), Logstash reads it with `codec => json` | `xgmon/jsonlog.py` writes JSON lines |
| 2 | **32 / 32 documents also tagged `_grokparsefailure`** | every line goes through all three metric grok patterns; any line without that metric fails | no grok needed any more |
| 3 | `log_message` is a **2-item array** (`["2026-11-29 ... F1 Score: 0.66", "F1 Score: 0.66"]`) | grok writes back into `message` without `overwrite` | — (no grok) |
| 4 | `f1_score` mapped as **`text`** → cannot be averaged or plotted in Kibana | grok `%{NUMBER:f1_score}` without `:float`, no index template | `elk/setup/index-template.json` maps every metric as `double` |
| 5 | False positive rate logged as `[0. 0. 0.41666667]`, grok keeps only the **first** number | numpy array printed into a text line | one number per field |
| 6 | Model coefficients split into **several broken documents** | multi-line numpy print, no multiline codec | one JSON object per physical line |
| 7 | `@timestamp` = time Logstash read the line (03:52:16), not the event time (03:51:05) | no `date` filter | JSON `@timestamp` = event time (UTC) |
| 8 | Indices **yellow** | single node, default 1 replica | template sets 0 replicas → green |
| 9 | Training run with `elasticnet` + `liblinear` → `Model training failed`, then **immediate retry with no wait** | random hyperparameters sklearn rejects; `continue` skips `time.sleep(120)` | one deterministic, calibrated model |
| 10 | Drift "detected" in **exactly 5%** of every batch (3 of 64) | `detect_drift` changes 5% of rows itself and logs those rows as detected | real PSI + KS detection with calibrated thresholds (`xgmon/drift.py`) |
| 11 | Batch F1 = 0.41 | each batch is a new `make_classification(random_state=randint(...))` problem, unrelated to the training data | real Euro 2024 matches, real labels |
| 12 | Restart = everything ingested again | `sincedb_path => "/dev/null"` and no document id | sincedb in a volume + `document_id => event_id` |

Also: Kibana got `ELASTICSEARCH_URL` (Kibana 6 name, ignored in 7.x) and a hard-coded
encryption key; `filebeat.yml` and `logstash_ingest_data/Air_Quality.csv` were not used by
any service; `depends_on` had no health conditions; ports were open on `0.0.0.0` with
security disabled. `metricbeat.yml` was valid (checked with `metricbeat test config`) and is
kept with small changes.
