"""Data-quality profile of a prepared dataset, for the validation dashboard.

Everything here is computed from the cleaned grid the engine trains on (and, when available, the
missing-value mask *before* short-gap interpolation). Nothing is estimated or invented: the charts
show exactly what is in the file.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _r(v, d=2):
    return None if v is None or not np.isfinite(v) else round(float(v), d)


def profile(flow: np.ndarray, sensor_ids, start, interval_min: int, t_train: int, t_val: int,
            raw_missing: np.ndarray | None = None, report: dict | None = None, max_sensors: int = 80) -> dict:
    flow = np.asarray(flow, dtype=float)
    T, N = flow.shape
    spd = 1440 // interval_min
    start = pd.Timestamp(start) if start is not None else pd.Timestamp("2000-01-03")
    ts = pd.date_range(start, periods=T, freq=f"{interval_min}min")
    days = int(np.ceil(T / spd))
    fin = np.isfinite(flow)
    raw_miss = raw_missing if raw_missing is not None and raw_missing.shape == flow.shape else ~fin

    # ---- missing-data heatmap: sensor x day (% of readings missing), before and after interpolation
    day_idx = np.arange(T) // spd
    raw_pct = np.zeros((N, days)); fin_pct = np.zeros((N, days))
    for d in range(days):
        sl = day_idx == d
        raw_pct[:, d] = raw_miss[sl].mean(0) * 100
        fin_pct[:, d] = (~fin[sl]).mean(0) * 100
    worst = np.argsort(-raw_pct.mean(1), kind="stable")
    keep = np.sort(worst[:max_sensors]) if N > max_sensors else np.arange(N)
    day_labels = [str((start + pd.Timedelta(days=d)).date()) for d in range(days)]
    split_of_day = ["train" if (d + 1) * spd <= t_train else "test" if d * spd >= t_val else "val" for d in range(days)]

    # ---- weekday x hour mean flow (per sensor, averaged over the network)
    hours = ts.hour.values; dows = ts.dayofweek.values
    city = np.nanmean(np.where(fin, flow, np.nan), axis=1) if N else np.zeros(T)
    heat = np.full((7, 24), np.nan)
    for d in range(7):
        for h in range(24):
            m = (dows == d) & (hours == h)
            if m.any() and np.isfinite(city[m]).any():
                heat[d, h] = np.nanmean(city[m])

    # ---- weekday / weekend average day (per sensor mean, hourly resolution)
    wk = dows < 5
    prof_wd = [_r(np.nanmean(city[wk & (hours == h)])) if (wk & (hours == h)).any() else None for h in range(24)]
    prof_we = [_r(np.nanmean(city[~wk & (hours == h)])) if ((~wk) & (hours == h)).any() else None for h in range(24)]

    # ---- distribution of readings
    vals = flow[fin]
    if vals.size:
        hi = float(np.nanpercentile(vals, 99.5)) or 1.0
        counts, edges = np.histogram(np.clip(vals, 0, hi), bins=30, range=(0, hi))
        hist = {"edges": [round(float(e), 1) for e in edges], "counts": counts.astype(int).tolist(),
                "p50": _r(np.percentile(vals, 50), 1), "p95": _r(np.percentile(vals, 95), 1), "max": _r(vals.max(), 1),
                "zeros_pct": _r((vals == 0).mean() * 100, 2)}
    else:
        hist = {"edges": [], "counts": [], "p50": None, "p95": None, "max": None, "zeros_pct": None}

    # ---- per-sensor coverage and level
    cov = fin.mean(0)
    sens = [{"id": str(sensor_ids[i]), "coverage": _r(cov[i] * 100, 1), "raw_coverage": _r((1 - raw_miss[:, i].mean()) * 100, 1),
             "mean": _r(np.nanmean(flow[:, i]) if fin[:, i].any() else np.nan, 1)} for i in range(N)]

    # ---- daily network totals and anomalous days (more than 12% from the median of the same day type)
    totals = np.array([np.nansum(flow[day_idx == d]) for d in range(days)])
    miss_day = np.array([(~fin[day_idx == d]).mean() * 100 for d in range(days)])
    dow_day = [(start + pd.Timedelta(days=d)).dayofweek for d in range(days)]
    anomalies = []
    full_days = [d for d in range(days) if (day_idx == d).sum() == spd]
    for d in full_days:
        same = [e for e in full_days if (dow_day[e] >= 5) == (dow_day[d] >= 5) and e != d and miss_day[e] < 20]
        if len(same) < 2 or miss_day[d] > 20:
            continue
        ref = float(np.median(totals[same]))
        if ref > 0 and abs(totals[d] / ref - 1) > 0.12:
            anomalies.append({"day": day_labels[d], "dow": DOW[dow_day[d]], "total": _r(totals[d], 0), "typical": _r(ref, 0),
                              "change_pct": _r((totals[d] / ref - 1) * 100, 1)})
    daily = [{"day": day_labels[d], "dow": DOW[dow_day[d]], "total": _r(totals[d], 0), "missing_pct": _r(miss_day[d], 2), "split": split_of_day[d]} for d in range(days)]

    # ---- cleaning funnel (rows) and cell accounting (grid)
    r = report or {}
    cells = int(T * N)
    funnel = None
    if r.get("rows_read") is not None:
        funnel = [{"stage": "Rows read", "n": int(r["rows_read"])},
                  {"stage": "Valid timestamp", "n": int(r["rows_read"] - r.get("bad_timestamps", 0))},
                  {"stage": "Rows used", "n": int(r.get("rows_used", 0))},
                  {"stage": "Unique (time, sensor)", "n": int(r.get("rows_used", 0) - r.get("duplicates", 0))}]
    grid = {"cells": cells, "observed": int((~raw_miss).sum()), "interpolated": int(raw_miss.sum() - (~fin).sum()),
            "missing": int((~fin).sum())}

    # ---- simple quality score (transparent formula, shown with its parts)
    parts = {"completeness": _r((1 - (~fin).mean()) * 100, 1) if cells else 0,
             "history": _r(min(T / spd / 28, 1) * 100, 1),
             "sensors_kept": _r(100 * N / max(N + len(r.get("sensors_dropped", []) or []), 1), 1),
             "clean_rows": _r(100 * (1 - (r.get("bad_timestamps", 0) + r.get("non_numeric", 0) + r.get("negative", 0)) / max(r.get("rows_read", 1) or 1, 1)), 1) if r else 100.0}
    score = round(0.4 * parts["completeness"] + 0.25 * parts["history"] + 0.15 * parts["sensors_kept"] + 0.2 * parts["clean_rows"], 1)

    return {"missing": {"sensors": [str(sensor_ids[i]) for i in keep], "days": day_labels, "split": split_of_day,
                        "raw": np.round(raw_pct[keep], 1).tolist(), "final": np.round(fin_pct[keep], 1).tolist(), "shown": int(len(keep)), "total": int(N)},
            "heat": {"dows": DOW, "values": [[_r(v, 1) for v in row] for row in heat], "unit": f"vehicles / {interval_min} min / sensor"},
            "profile": {"weekday": prof_wd, "weekend": prof_we},
            "hist": hist, "sensors": sens, "daily": daily, "anomalies": anomalies, "funnel": funnel, "grid": grid,
            "score": {"value": score, "parts": parts, "formula": "0.4·completeness + 0.25·history (28 days = 100) + 0.15·sensors kept + 0.2·clean rows"}}
