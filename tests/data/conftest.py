"""Shared helpers for data-layer tests: small, hand-made event frames."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from logpulse.data.bgl_parser import PARSED_COLUMNS

_DEFAULTS = {
    "component": "R00", "location": "R00-M0", "source": "KERNEL", "level": "INFO", "raw_level": "INFO",
    "message": "instruction cache parity error corrected", "request_id": None, "instance_id": None,
    "latency_s": np.nan, "status_code": np.nan, "duration_s": np.nan, "is_alert": False, "alert_type": None,
}


def make_events(rows: list[dict], dataset: str = "bgl") -> pd.DataFrame:
    """Events without template columns. Each row needs ``ts`` (UTC string); other fields default."""
    records = []
    for i, r in enumerate(rows, start=1):
        rec = {**_DEFAULTS, **{k: v for k, v in r.items() if k != "ts"}}
        rec.update(event_id=f"{dataset}:{i}", dataset=dataset, line_no=i, timestamp=pd.Timestamp(r["ts"], tz="UTC"))
        records.append(rec)
    df = pd.DataFrame(records, columns=PARSED_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("ns")
    for col in ("latency_s", "status_code", "duration_s"):
        df[col] = df[col].astype("float64")
    df["is_alert"] = df["is_alert"].astype(bool)
    return df.sort_values(["timestamp", "line_no"]).reset_index(drop=True)


@pytest.fixture
def events_factory():
    return make_events
