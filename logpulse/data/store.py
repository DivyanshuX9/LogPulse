"""Read-only data store API for LogPulse agents (per architecture.md §8.1)."""
from __future__ import annotations

import functools
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from logpulse import config
from logpulse.contracts import EvidenceRef


def _to_utc_ts(value: datetime | pd.Timestamp | str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _resolve_processed(dataset: str, source: str, name: str) -> Path:
    return config.PROCESSED_DIR / source / dataset / name


@functools.lru_cache(maxsize=16)
def _read_parquet_cached(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Processed file not found: {path}")
    return pd.read_parquet(path)


def _filter_frame(
    df: pd.DataFrame,
    time_col: str,
    start: datetime | None = None,
    end: datetime | None = None,
    components: list[str] | None = None,
) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    mask = pd.Series(True, index=df.index)
    if time_col in df.columns:
        ts = pd.to_datetime(df[time_col], utc=True)
        if start is not None:
            mask &= ts >= _to_utc_ts(start)
        if end is not None:
            mask &= ts < _to_utc_ts(end)
    if components is not None and "component" in df.columns:
        comp_set = set(components)
        mask &= df["component"].isin(comp_set)
    return df.loc[mask].copy()


def load_events(
    dataset: str,
    source: str = config.DEFAULT_SOURCE,
    start: datetime | None = None,
    end: datetime | None = None,
    components: list[str] | None = None,
) -> pd.DataFrame:
    path = _resolve_processed(dataset, source, "events.parquet")
    if not path.exists():
        raise FileNotFoundError(f"Processed file not found: {path}")

    # For large files (e.g. full BGL), avoid caching the whole DataFrame in memory;
    # use Parquet predicate pushdown when filters are provided.
    if path.stat().st_size > 20 * 1024 * 1024 and (start is not None or end is not None or components is not None):
        filters = []
        if start is not None:
            filters.append(("timestamp", ">=", _to_utc_ts(start)))
        if end is not None:
            filters.append(("timestamp", "<", _to_utc_ts(end)))
        if components is not None:
            filters.append(("component", "in", list(components)))
        return pd.read_parquet(path, filters=filters)

    df = _read_parquet_cached(str(path))
    return _filter_frame(df, "timestamp", start=start, end=end, components=components)


def load_metrics(
    dataset: str,
    source: str = config.DEFAULT_SOURCE,
    start: datetime | None = None,
    end: datetime | None = None,
    components: list[str] | None = None,
) -> pd.DataFrame:
    df = _read_parquet_cached(str(_resolve_processed(dataset, source, "metrics.parquet")))
    return _filter_frame(df, "window_start", start=start, end=end, components=components)


def load_templates(dataset: str, source: str = config.DEFAULT_SOURCE) -> pd.DataFrame:
    return _read_parquet_cached(str(_resolve_processed(dataset, source, "templates.parquet"))).copy()


def load_incidents(dataset: str, source: str = config.DEFAULT_SOURCE) -> pd.DataFrame:
    return _read_parquet_cached(str(_resolve_processed(dataset, source, "incidents.parquet"))).copy()


def load_split(dataset: str, source: str = config.DEFAULT_SOURCE) -> dict:
    path = _resolve_processed(dataset, source, "split.json")
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def get_events_by_ids(
    event_ids: list[str],
    source: str = config.DEFAULT_SOURCE,
) -> pd.DataFrame:
    if not event_ids:
        return pd.DataFrame()
    wanted = set(event_ids)
    frames: list[pd.DataFrame] = []
    for ds in config.DATASETS:
        path = _resolve_processed(ds, source, "events.parquet")
        if not path.exists():
            continue
        df = _read_parquet_cached(str(path))
        sub = df.loc[df["event_id"].isin(wanted)]
        if not sub.empty:
            frames.append(sub)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def get_time_range(
    dataset: str,
    source: str = config.DEFAULT_SOURCE,
) -> tuple[datetime, datetime]:
    df = _read_parquet_cached(str(_resolve_processed(dataset, source, "events.parquet")))
    ts = pd.to_datetime(df["timestamp"], utc=True)
    return ts.min().to_pydatetime(), ts.max().to_pydatetime()


def to_evidence(rows: pd.DataFrame, max_items: int = 5) -> list[EvidenceRef]:
    if rows.empty or max_items <= 0:
        return []
    refs: list[EvidenceRef] = []
    for row in rows.head(max_items).itertuples(index=False):
        ts = _to_utc_ts(getattr(row, "timestamp")).to_pydatetime()
        msg = str(getattr(row, "message", "") or "")
        refs.append(
            EvidenceRef(
                event_id=str(getattr(row, "event_id")),
                timestamp=ts,
                component=str(getattr(row, "component")),
                template_id=str(getattr(row, "template_id", "") or ""),
                level=str(getattr(row, "level", "INFO") or "INFO"),
                snippet=msg[:240],
            )
        )
    return refs
