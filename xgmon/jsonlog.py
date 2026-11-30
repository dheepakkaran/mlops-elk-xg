"""One JSON object per log line.

The starter wrote plain text ("2024-01-01 10:00:00,123 - INFO - F1 Score: 0.66")
and then told Logstash to read it with `codec => json`. Every line failed JSON
parsing, and the numbers had to be fished out with grok as strings. Here the
program writes the numbers as JSON numbers, so Logstash does no guessing and
Elasticsearch maps them as floats.
"""
from __future__ import annotations

import json
import logging
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1


def _clean(v):
    """Make numpy / NaN values JSON-safe (NaN is not valid JSON)."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    return v


class JsonFormatter(logging.Formatter):
    def __init__(self, service: str):
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        doc = {
            "@timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc)
            .isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "event_id": str(uuid.uuid4()),
            "schema_version": SCHEMA_VERSION,
            "service": self.service,
            "log_level": record.levelname,
            "message": record.getMessage(),
        }
        doc.update(_clean(getattr(record, "fields", {})))
        if record.exc_info:
            doc["error"] = self.formatException(record.exc_info)
        # one physical line per event, even for tracebacks (the starter's
        # multi-line numpy arrays became several broken documents)
        return json.dumps(doc, separators=(",", ":"), sort_keys=True)


def get_logger(service: str, log_file: str | Path) -> logging.Logger:
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"xgmon.{service}.{log_file}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(JsonFormatter(service))
        logger.addHandler(fh)
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(sh)
    return logger


def emit(logger: logging.Logger, level: int, event_type: str, message: str, **fields) -> None:
    logger.log(level, message, extra={"fields": {"event_type": event_type, **fields}})
