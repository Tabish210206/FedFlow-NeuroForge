"""SYNTHETIC demonstration data for the India Pilot workspace.

These are NOT Mumbai traffic readings. They are generated from smooth daily profiles plus noise so the
workspace is fully usable before real data arrives. Corridor names and sensor positions are notional.
Every dataset built from this file is labelled SYNTHETIC in the API and in the dashboard, and the
real-data path (CSV upload) is identical.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

CORRIDORS = {
    # name: (anchor lat, lon, step lat, step lon, peak shape, junction codes)
    "Western Express Highway": (19.1197, 72.8486, -0.0105, 0.0030, "am", ["WEH-J1", "WEH-J2"]),
    "Eastern Express Highway": (19.0760, 72.9080, -0.0098, 0.0035, "am", ["EEH-J1", "EEH-J2"]),
    "South Mumbai (Marine Drive-Worli)": (18.9440, 72.8230, 0.0100, -0.0010, "pm", ["SOM-J1", "SOM-J2"]),
    "Link roads (JVLR-SCLR)": (19.1330, 72.8860, -0.0060, 0.0100, "mix", ["LNK-J1", "LNK-J2"]),
}
APPROACHES = ["N", "S", "E", "W"]


def _profile(kind: str, hours: np.ndarray, approach: str, weekend: bool) -> np.ndarray:
    g = lambda mu, sig: np.exp(-0.5 * ((hours - mu) / sig) ** 2)
    base = 0.25 + 0.35 * g(13, 4)
    am, pm = g(9.2, 1.6), g(18.5, 1.9)
    if kind == "am":
        w = (1.0, 0.55) if approach in "NW" else (0.55, 1.0)
    elif kind == "pm":
        w = (0.6, 1.0) if approach in "NW" else (1.0, 0.6)
    else:
        w = (0.85, 0.85)
    p = base + w[0] * am + w[1] * pm
    if weekend:
        p = 0.45 + 0.5 * g(12, 4.5) + 0.35 * g(19.5, 2.2)
    return p


def generate(days: int = 21, start: str = "2025-06-02", seed: int = 11, interval_min: int = 5) -> pd.DataFrame:
    """Long-format CSV frame. Dates use dd/mm/yyyy HH:MM so the day-first path is exercised."""
    rng = np.random.default_rng(seed)
    steps = days * 1440 // interval_min
    ts = pd.date_range(start, periods=steps, freq=f"{interval_min}min")
    hours = ts.hour.values + ts.minute.values / 60.0
    weekend = (ts.dayofweek.values >= 5)
    day_idx = (ts.normalize() - ts[0].normalize()).days.values
    day_factor = rng.normal(1.0, 0.06, size=days)[day_idx]                 # day-to-day variation
    rain = np.zeros(days); rain[days // 2] = 0.78                           # one disrupted day (flow drops)
    rain_f = np.where(rain[day_idx] > 0, rain[day_idx], 1.0)
    rows = []
    for cname, (lat0, lon0, dlat, dlon, kind, juncs) in CORRIDORS.items():
        for ji, j in enumerate(juncs):
            for ai, a in enumerate(APPROACHES):
                cap = rng.uniform(55, 95)
                prof = np.where(weekend, 0.0, 1.0) * _profile(kind, hours, a, False) + np.where(weekend, 1.0, 0.0) * _profile(kind, hours, a, True)
                lam = cap * prof * day_factor * rain_f * (0.9 + 0.2 * ji)
                flow = rng.poisson(np.maximum(lam, 0.5) * 1.0).astype(float) + rng.normal(0, 1.5, size=steps)
                flow = np.maximum(np.round(flow), 0)
                # outages: a few 1-3 hour gaps, scattered single misses
                for _ in range(rng.integers(0, 3)):
                    s = rng.integers(0, steps - 40); flow[s:s + rng.integers(12, 36)] = np.nan
                flow[rng.random(steps) < 0.002] = np.nan
                df = pd.DataFrame({"timestamp": ts.strftime("%d/%m/%Y %H:%M"), "sensor_id": f"{j}-{a}", "junction_id": j, "approach": a,
                                   "corridor": cname, "lat": round(lat0 + dlat * ji + 0.0006 * ai, 5), "lon": round(lon0 + dlon * ji + 0.0006 * ai, 5),
                                   "flow": flow, "_t": np.arange(steps)})
                rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out = out.sort_values(["_t", "sensor_id"], kind="stable").drop(columns="_t")
    return out


if __name__ == "__main__":
    import sys
    df = generate()
    df.to_csv(sys.argv[1] if len(sys.argv) > 1 else "mumbai_demo_synthetic.csv", index=False)
    print(len(df), "rows")
