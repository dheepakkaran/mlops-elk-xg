# MLOps Lab 5: Monitoring an xG Model with Elasticsearch, Logstash and Kibana (ELK)

[![tests](https://github.com/dheepakkaran/mlops-elk-xg/actions/workflows/tests.yml/badge.svg)](https://github.com/dheepakkaran/mlops-elk-xg/actions/workflows/tests.yml)

This repo started from the course lab **`Labs/ELK_Labs/ELK_Docker`**: a Docker Compose ELK stack, a script that retrains an Iris model every 2 minutes, and a "drift detection" script, with logs shipped to Kibana through Logstash. The first commit is that starter, untouched.

The lab's core concept is **ML observability with the ELK stack**: the ML code writes logs → Logstash parses and routes them → Elasticsearch stores them with the right types → Kibana shows dashboards and alerts. I ran the starter first and measured what reached Elasticsearch: **every document failed parsing, every metric was stored as text, and the drift detector reported drift it had injected itself** ([docs/STARTER-FINDINGS.md](docs/STARTER-FINDINGS.md)). I rebuilt each stage so that the pipeline really works, and closed the loop: alerts trigger retraining, and a promotion gate decides whether the new model goes live.

The model is my soccer expected-goals (xG) model: trained on **World Cup 2022** shots, then put "in production" on **Euro 2024** matches, 3 matches per batch, in kick-off order.

| | |
|---|---|
| **Log lines → documents** | 206 / 206 shipped, **0 parse failures** (starter: 32 / 32 failed) |
| **Metric types** | every metric mapped as `double` (starter: `text`, not chartable) |
| **Real drift found** | `under_pressure` tagged on **30%** of Euro shots vs **17%** at the World Cup → alerts in batches 1, 2, 4, 5 |
| **Retraining loop** | 3 retrains triggered, promotion gate: v3 **promoted**, v2 and v4 **rejected** |
| **Dashboard** | 7 panels imported automatically (starter: none) |
| **Tests** | 26 unit tests + 6 integration tests against the live stack, all run by GitHub Actions |

![Kibana dashboard](docs/images/kibana-dashboard.png)

### Where to find each README item (TA checklist)

| TA asked for | Section |
|---|---|
| What to install, with versions | [1. What to install](#1-what-to-install) |
| How to set up the environment and dependencies | [2. Set up](#2-set-up) |
| Exact steps to run the code | [3. Run](#3-run) |
| What a successful run looks like | [4. What a successful run looks like](#4-what-a-successful-run-looks-like) |
| The changes made and what they do | [5. What I changed, and why](#5-what-i-changed-and-why) |

---

## How this lab differs from my Labs 1–4

All my labs use the same shot data on purpose, so the work goes into each lab's MLOps topic instead of data cleaning. No code is copied from earlier labs.

| | Lab 1 | Lab 2 | Lab 3 | Lab 4 | **Lab 5 (this repo)** |
|---|---|---|---|---|---|
| Course folder | `Github_Labs/Lab2` | `Airflow_Labs/Lab_2` | `Mlflow_Labs/Lab2` | `TFDV_Labs/TFDV_Lab1` | **`ELK_Labs/ELK_Docker`** |
| Topic | CI/CD | orchestration | experiment tracking | data validation | **logging, monitoring, alerting** |
| Question | does the code still pass? | does training run in order? | which model is champion? | is this data safe to use? | **how is the live model doing, and when must it be retrained?** |
| Main tool | GitHub Actions | Airflow | MLflow | TFDV | **Elasticsearch, Logstash, Kibana** |
| When it runs | on push | on schedule | per experiment | before training / serving | **continuously, after deployment** |

---

## Architecture

```
 train_model.py ──► logs/training.log ─────────┐        JSON lines, one event per line,
 drift_detection.py ─► logs/drift_detection.log ┤        numbers as numbers, event_id + event time
   │  (scores each Euro 2024 batch,             │
   │   drift + performance checks,              ▼
   │   alerts, retrain + promotion gate)   ┌──────────┐  codec json, route by event_type,
   │                                       │ Logstash │  bad lines → xg-deadletter,
   │                                       └────┬─────┘  _id = event_id (no duplicates)
   │                                            ▼
   │                            ┌───────────────────────────────┐  index template (setup job):
   │                            │ Elasticsearch                 │  metrics = double, 0 replicas
   │                            │  xg-training   training runs  │
   │                            │  xg-monitoring batches, drift │
   │                            │  xg-alerts     alerts, retrain│
   │                            └──────────────┬────────────────┘
   │                                           ▼
   └─ retrain trigger ◄──────────── Kibana dashboard "xG model monitoring" (imported by kibana-setup job)
```

---

## 1. What to install

| Tool | Version I used | Notes |
|---|---|---|
| Docker Engine / Docker Desktop | 29.1 (any ≥ 24 with Compose v2) | needs **4 GB RAM free** for the three containers |
| Docker Compose | v2 (`docker compose`, not `docker-compose`) | ships with Docker Desktop |
| Python | **3.11** | 3.10–3.12 work |
| Git | any | |

- **Windows:** Docker Desktop with the WSL 2 backend; run all commands in a WSL (Ubuntu) terminal.
- **macOS (Intel or Apple Silicon):** Docker Desktop. The 7.17.25 images are multi-arch (amd64 + arm64).
- **Linux:** Docker Engine + compose plugin. No `vm.max_map_count` change is needed (single-node mode).

## 2. Set up

```bash
git clone https://github.com/dheepakkaran/mlops-elk-xg.git
cd mlops-elk-xg

python3.11 -m venv .venv
source .venv/bin/activate            # Windows (WSL) is the same
pip install -r requirements-dev.txt  # requirements.txt alone is enough to run, -dev adds pytest
```

## 3. Run

```bash
# 1. start the stack (first time pulls ~1.5 GB of images; --wait returns when all are healthy, ~1-2 min)
docker compose up -d --wait elasticsearch logstash kibana
docker compose up kibana-setup       # imports the dashboard, ends with "success":true

# 2. train the model (writes artifacts/ and logs/training.log)
python train_model.py

# 3. run the production monitor over Euro 2024 (17 batches, 2 s apart, under a minute)
python drift_detection.py

# 4. open the dashboard (time range: last 1 hour, auto-refresh 10 s)
#    http://localhost:5601/app/dashboards#/view/xg-monitoring

# optional: a fault drill — every shot 8 yards further out → distance alert in every batch
python drift_detection.py --inject distance+8 --no-retrain

# optional: stack monitoring with Metricbeat (needs root + Docker socket, so it is opt-in)
docker compose --profile infra up -d metricbeat

# tests
pytest                                                   # 26 unit tests, no stack needed
ES_URL=http://localhost:9200 KIBANA_URL=http://localhost:5601 pytest -m integration

# stop (add -v to also delete the indexed data)
docker compose down
```

## 4. What a successful run looks like

`python train_model.py` ends with:
```
INFO uncalibrated: brier 0.1951
INFO sigmoid: brier 0.1028
INFO isotonic: brier 0.1045
INFO model v1 trained: sigmoid, holdout brier 0.1028 (StatsBomb 0.0951)
```

`python drift_detection.py` prints one line per batch and every alert / decision, including:
```
WARNING ALERT data_drift: under_pressure=0.2816 > 0.1000 in batch 1
WARNING retraining triggered after batch 2: alerts in 2 of last 3 batches
INFO model v2 REJECTED: brier 0.0450 vs champion v1 0.0445 on newest batch
WARNING retraining triggered after batch 5: alerts in 2 of last 3 batches
INFO model v3 PROMOTED: brier 0.0461 vs champion v1 0.0477 on newest batch
...
INFO monitor finished
```

Then:
- `curl -s 'localhost:9200/_cat/indices/xg-*?v'` shows `xg-training`, `xg-monitoring`, `xg-alerts`, all **green**, with as many documents as there are lines in `logs/*.log`.
- The Kibana dashboard looks like the screenshot above: Brier per batch with the alert threshold, predicted xG vs actual goal rate, a drift heat map (the `under_pressure` row is red until model v3 is promoted, because v3's reference data includes Euro matches), alerts per batch, the model version stepping from 1 to 3, and the alert / training logs.
- `pytest -m integration` → `6 passed`.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `docker compose up --wait` times out or Elasticsearch exits with code 137 | Docker has too little memory. Give Docker Desktop at least 4 GB (Settings → Resources) and retry. |
| `port is already allocated` (9200, 9600, 5601) | Another Elasticsearch / Kibana is running. Stop it, or `docker compose down` an older copy of this lab. |
| `kibana-setup` fails | Kibana was not ready yet. Run `docker compose up kibana-setup` again. |
| Dashboard is empty | Set the time range to **Last 1 hour** (events carry their real time), and check that `python drift_detection.py` ran after the stack was up. |
| `docker-compose: command not found` | Use Compose v2: `docker compose` (with a space). |
| `python3.11: command not found` | Use any Python 3.10–3.12 (`python3 -m venv .venv`). |

---

## 5. What I changed, and why

Core concept first: the logging → Logstash → Elasticsearch → Kibana path, then the monitoring logic that feeds it.

### 5.1 Logs the stack can actually parse (`xgmon/jsonlog.py`)
The starter logged plain text and read it with `codec => json`, so every line failed. Now each event is **one JSON object on one line** with `@timestamp` (event time, UTC), a unique `event_id`, `event_type`, `service`, `schema_version` and the metrics as **JSON numbers**. numpy values are converted, NaN becomes `null` (NaN is not valid JSON), and tracebacks stay on one line, so the multi-line array problem is gone.

### 5.2 Logstash pipeline (`logstash/pipeline/xg.conf`)
| Starter | Now |
|---|---|
| `codec => json` on text → `_jsonparsefailure` on 100% | JSON lines, so the codec works |
| 4 grok patterns, numbers as strings, `message` duplicated into an array | no grok at all |
| `@timestamp` = read time | `@timestamp` = event time from the log |
| two indices by file | three indices by **meaning**: `xg-training`, `xg-monitoring`, `xg-alerts` |
| bad lines silently stored with failure tags | bad lines go to `xg-deadletter` (test checks it stays empty) |
| `sincedb_path => /dev/null` → duplicates on every restart | sincedb in a volume **and** `document_id => event_id` → re-reads overwrite (checked: restart, still 412 / 412) |
| Logstash default heap + 8 workers | 512 MB heap, 2 workers (with 256 MB the monitoring API answered HTTP 500) |

### 5.3 Index template (`elk/setup/index-template.json`, installed by the `setup` job)
Elasticsearch guesses a field's type from its first value; the starter's metrics became `text`. The template maps every metric as `double`, counters as `integer`, flags as `boolean`, strings as `keyword`, and turns unknown whole numbers into `double` too (a Brier score logged first as `0` must not become an integer field). `number_of_replicas: 0` makes the single-node indices green. The `setup` job runs **before** Logstash starts, so the first document already gets the right types.

### 5.4 Docker Compose (`docker-compose.yml`)
- Healthchecks on Elasticsearch, Logstash and Kibana; `depends_on` with `service_healthy` / `service_completed_successfully` (the starter started Logstash and Kibana before Elasticsearch could answer).
- Two one-shot jobs: `setup` (index template) and `kibana-setup` (imports the dashboard).
- Kibana: `ELASTICSEARCH_HOSTS` (the starter's `ELASTICSEARCH_URL` is the Kibana 6 name) and no hard-coded encryption key in git.
- Ports bound to `127.0.0.1` (security is off, so the data must not be reachable from the network).
- Logs live in `./logs`, mounted read-only, instead of inside the Logstash config folder.
- Removed `filebeat.yml` (no service used it; it pointed at TLS certs that do not exist) and `Air_Quality.csv` (never mounted or read). Metricbeat kept, behind the `infra` profile.
- One variable for the version: 7.16.2 → **7.17.25**, the last 7.x line.

### 5.5 Dashboard as code (`elk/kibana/build_saved_objects.py` → `xg-dashboard.ndjson`)
The starter had no Kibana objects. The generator writes 4 index patterns, 5 Vega-Lite charts, 2 saved searches and the dashboard; `kibana-setup` imports them. A test fails if the `.ndjson` is out of date with the generator.

### 5.6 Real drift detection (`xgmon/drift.py`, used by `drift_detection.py`)
The starter changed 5% of each batch itself and logged those rows as "drift detected", so it always "found" 5%. Now:
- **PSI** (Population Stability Index) for every feature against the training data: 10 quantile bins for `distance` / `angle` (plus a KS test p-value), 0/1 shares for the 7 binary features.
- **Thresholds are calibrated, not guessed**: the 99th percentile of PSI over 200 clean batches resampled from the training matches, never below 0.10. A clean batch alerts on any feature < 10% of the time (tested).
- Result on real data: the detector flags `under_pressure` (StatsBomb tagged pressure on 30% of Euro shots vs 17% at the World Cup), the same skew my Lab 4 TFDV gate found with a different method.

### 5.7 Performance monitoring with real labels
The starter's batches were new random `make_classification` problems, so its F1 was noise. Here each batch is 3 real matches, and the labels (goal or not) are known after the match. Per batch: Brier score, log loss, ROC-AUC, **calibration gap** (mean predicted xG − actual goal rate), and the StatsBomb xG Brier on the same shots as a baseline. Brier and gap thresholds are calibrated the same way as drift (99th percentile over clean held-out batches of the same size).

### 5.8 Alert → retrain → promotion gate
- An alert is its own event (`event_type: alert`, with `alert_type`, `metric`, `value`, `threshold`) in `xg-alerts`.
- **Trigger:** alerts in 2 of the last 3 batches (with a cooldown of 3 batches).
- **Challenger:** trained on the World Cup training matches + the Euro batches seen so far, **except the newest batch**.
- **Gate:** champion and challenger are scored on that newest batch, which neither was trained on; the challenger goes live only if its Brier is lower or equal. Every decision is logged with both scores. Version numbers never repeat (a rejected v2 means the next challenger is v3).
- In the real run: v2 rejected (0.0450 vs 0.0445), **v3 promoted** (0.0461 vs 0.0477), v4 rejected (0.1281 vs 0.1258). After v3, the `under_pressure` alerts stop, because the new reference data includes Euro shots.

### 5.9 Training (`train_model.py`)
- One reproducible run on real data (split **by match**, so shots from one game are never on both sides) instead of a 20-minute loop with random hyperparameters and label noise. The starter's invalid combinations (e.g. `elasticnet` + `liblinear`) failed and, because `continue` skipped the sleep, retried in a tight loop.
- Class-weighted logistic regression, then **probability calibration** (sigmoid vs isotonic, chosen by Brier on held-out matches): Brier **0.195 → 0.103** (StatsBomb: 0.095).
- Writes `artifacts/model_vN.joblib`, `model_vN.json` (metrics + calibrated thresholds) and the reference data the monitor compares against.

### 5.10 Tests and CI
- `tests/test_data.py`, `test_jsonlog.py`, `test_drift.py`, `test_pipeline.py`, `test_configs.py`: 26 unit tests (PSI maths, threshold calibration, the real `under_pressure` skew, a fault drill caught in 17 / 17 batches, the gate rule, compose/template/pipeline checks).
- `tests/test_elk_integration.py`: 6 tests against the live stack — every log line is exactly one document, zero parse failures, metrics mapped as `double`, `@timestamp` equals the event time, indices green, dashboard imported.
- `.github/workflows/tests.yml`: unit tests, then a second job that runs `logstash --config.test_and_exit`, starts the real stack, imports the dashboard, runs training + monitor and the integration tests.

### 5.11 How the work was done
The first commit is the untouched starter. Each change was built on its own branch and merged with `--no-ff`, so every feature is one merge commit in the [history](https://github.com/dheepakkaran/mlops-elk-xg/commits/main):

| Branch | Change |
|---|---|
| `feat/json-logging` | structured JSON logs + xG shot data (5.1) |
| `feat/real-drift-detection` | PSI + KS drift with calibrated thresholds (5.6) |
| `feat/calibrated-training` | reproducible calibrated training on real data (5.9) |
| `feat/monitor-retrain-gate` | performance alerts, retrain trigger, promotion gate (5.7, 5.8) |
| `fix/logstash-pipeline` | JSON codec, routing, dead-letter index, index template (5.2, 5.3) |
| `fix/compose-stack` | healthchecks, setup jobs, version bump, cleanup (5.4) |
| `feat/kibana-dashboard` | dashboard as code (5.5) |
| `ci/integration-tests` | unit + live-stack integration tests in GitHub Actions (5.10) |
| `docs/readme` | this README, starter findings, screenshot |
| `ci/node24` | `upload-artifact` v7 (no Node 20 deprecation warning) |

---

## Files

| Path | What |
|---|---|
| `train_model.py` | trains + calibrates the xG model, writes artifacts and training logs |
| `drift_detection.py` | production monitor: drift, performance, alerts, retrain trigger, promotion gate |
| `xgmon/` | shared code: `data.py`, `jsonlog.py`, `drift.py`, `model.py` |
| `logstash/pipeline/xg.conf`, `logstash/config/logstash.yml` | Logstash pipeline and settings |
| `elk/setup/` | index template + the two setup scripts |
| `elk/kibana/` | dashboard generator and the generated `xg-dashboard.ndjson` |
| `docker-compose.yml`, `metricbeat.yml` | the stack |
| `data/shots.csv` | 2,734 shots, StatsBomb open data (World Cup 2022 + Euro 2024) |
| `docs/STARTER-FINDINGS.md` | what the starter did when I ran it |
| `tests/`, `.github/workflows/tests.yml` | tests and CI |

Data: [StatsBomb open data](https://github.com/statsbomb/open-data) (free for non-commercial use, credit StatsBomb).
