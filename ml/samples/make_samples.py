"""Generate the India Pilot sample CSVs (SYNTHETIC, clearly labelled).

    python samples/make_samples.py            # writes the three CSVs next to this script

These files are NOT real Mumbai traffic readings. Corridor names are notional and positions are
approximate. They exist so the upload -> validation -> zones -> federated training -> twin -> signals
workflow can be demonstrated end to end with a realistic file shape. Uploaded through the UI they are
labelled "uploaded, not verified by FedFlow"; say clearly in any presentation that they are synthetic.

  1. fedflow_sample_mumbai_4weeks_5min.csv   clean long format, 40 approach detectors at 10 junctions on
                                             5 corridors, 28 days, coordinates, a rain day and an incident
  2. fedflow_sample_mumbai_messy_2weeks.csv  same shape with real-world faults injected (different column
                                             names, duplicates, negatives, text values, bad timestamps,
                                             a dead detector, a stuck detector, an outage)
  3. fedflow_sample_wide_15min.csv           wide format (timestamp + one column per detector), 15-minute
                                             counts, no coordinates or zones (tests automatic clustering)
"""
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fedflow.demo_data import _profile  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
APPROACHES = ["N", "S", "E", "W"]
# name: (anchor lat, lon, step lat, step lon, peak shape, junction codes) -- notional, for display only
CORRIDORS = {
    "Western Express Hwy": (19.1360, 72.8520, -0.0240, 0.0020, "am", ["WEH-ANDHERI", "WEH-BANDRA"]),
    "Eastern Express Hwy": (19.0990, 72.9160, -0.0230, -0.0060, "am", ["EEH-GHATKOPAR", "EEH-SION"]),
    "LBS Marg": (19.1150, 72.9050, -0.0180, -0.0120, "mix", ["LBS-KURLA", "LBS-KAMANI"]),
    "SV Road": (19.1080, 72.8400, -0.0200, 0.0010, "mix", ["SVR-SANTACRUZ", "SVR-KHAR"]),
    "Marine Drive-Worli": (18.9440, 72.8230, 0.0300, -0.0040, "pm", ["SOM-CHURCHGATE", "SOM-WORLI"]),
}


def simulate(days: int, interval_min: int, corridors: dict, seed: int, start: str = "2025-06-02",
             rain_day: int | None = None, incident: tuple | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = days * 1440 // interval_min
    ts = pd.date_range(start, periods=steps, freq=f"{interval_min}min")
    hours = ts.hour.values + ts.minute.values / 60.0
    weekend = ts.dayofweek.values >= 5
    day_idx = (ts.normalize() - ts[0].normalize()).days.values
    day_factor = rng.normal(1.0, 0.05, size=days)[day_idx]
    rain = np.ones(days)
    if rain_day is not None:
        rain[rain_day] = 0.72                                          # heavy rain: demand drops ~28%
    rain_f = rain[day_idx]
    scale = interval_min / 5.0
    rows = []
    for cname, (lat0, lon0, dlat, dlon, kind, juncs) in corridors.items():
        for ji, j in enumerate(juncs):
            for ai, a in enumerate(APPROACHES):
                cap = rng.uniform(45, 105) * (1.15 if a in "NS" else 0.85)
                prof = np.where(weekend, _profile(kind, hours, a, True), _profile(kind, hours, a, False))
                lam = cap * prof * day_factor * rain_f * (0.9 + 0.15 * ji) * scale
                if incident and incident[0] == j:
                    _, d0, h0, dur_h = incident                         # approach blocked, flow collapses then recovers
                    m = (day_idx == d0) & (hours >= h0) & (hours < h0 + dur_h)
                    lam = np.where(m, lam * (0.25 if a in "NS" else 1.35), lam)
                flow = rng.poisson(np.maximum(lam, 0.3)).astype(float)
                flow = np.maximum(np.round(flow + rng.normal(0, 1.2 * scale, size=steps)), 0)
                flow[rng.random(steps) < 0.0015] = np.nan                # scattered missing readings
                rows.append(pd.DataFrame({"timestamp": ts, "sensor_id": f"{j}-{a}", "junction_id": j, "approach": a, "corridor": cname,
                                          "lat": round(lat0 + dlat * ji + 0.0007 * [0, 1, 0, -1][ai], 5),
                                          "lon": round(lon0 + dlon * ji + 0.0007 * [1, 0, -1, 0][ai], 5),
                                          "flow": flow, "_t": np.arange(steps)}))
    out = pd.concat(rows, ignore_index=True).sort_values(["_t", "sensor_id"], kind="stable").drop(columns="_t")
    return out.reset_index(drop=True)


def clean_long(path):
    df = simulate(28, 5, CORRIDORS, seed=21, rain_day=17, incident=("LBS-KURLA", 22, 8.0, 2.5))
    df["timestamp"] = df["timestamp"].dt.strftime("%d/%m/%Y %H:%M")
    df.to_csv(path, index=False, float_format="%g")
    return df


def messy_long(path):
    sub = {k: CORRIDORS[k] for k in ("Western Express Hwy", "Eastern Express Hwy", "LBS Marg")}
    df = simulate(14, 5, sub, seed=5, start="2025-07-07")
    rng = np.random.default_rng(9)
    df["flow"] = df["flow"].astype(object)
    # a dead detector (35% coverage -> dropped) and a stuck one (constant -> warned)
    dead = df["sensor_id"] == "EEH-SION-W"
    df.loc[dead & (rng.random(len(df)) < 0.65), "flow"] = np.nan
    stuck = df["sensor_id"] == "LBS-KAMANI-E"
    df.loc[stuck, "flow"] = 42.0
    # 8-hour outage on one junction (kept missing, windows excluded)
    t = df["timestamp"]
    out = df["junction_id"].eq("WEH-BANDRA") & (t >= "2025-07-11 06:00") & (t < "2025-07-11 14:00")
    df.loc[out, "flow"] = np.nan
    # negatives and text values
    idx = rng.choice(len(df), 140, replace=False); df.loc[idx, "flow"] = -df.loc[idx, "flow"].astype(float).fillna(5) - 1
    idx = rng.choice(len(df), 90, replace=False); df.loc[idx, "flow"] = rng.choice(["NA", "err", "--"], 90)
    df["timestamp"] = df["timestamp"].dt.strftime("%d/%m/%Y %H:%M")
    idx = rng.choice(len(df), 45, replace=False); df.loc[idx, "timestamp"] = rng.choice(["31/02/2025 10:00", "not recorded", "99/99/9999"], 45)
    dups = df.sample(350, random_state=3)
    df = pd.concat([df, dups]).sort_index(kind="stable")
    df = df.rename(columns={"timestamp": "date_time", "sensor_id": "detector_id", "flow": "vehicle_count", "junction_id": "junction",
                            "approach": "direction", "lat": "latitude", "lon": "longitude"})
    df.to_csv(path, index=False)
    return df


def wide(path):
    sub = {k: CORRIDORS[k] for k in ("Western Express Hwy", "SV Road", "Marine Drive-Worli")}
    df = simulate(21, 15, sub, seed=33, start="2025-08-04", rain_day=9)
    w = df.pivot(index="timestamp", columns="sensor_id", values="flow")
    w.columns = [c.replace("-", "_") for c in w.columns]
    w.index = w.index.strftime("%Y-%m-%d %H:%M")
    w.rename_axis("timestamp").reset_index().to_csv(path, index=False, float_format="%g")
    return w


if __name__ == "__main__":
    jobs = [("fedflow_sample_mumbai_4weeks_5min.csv", clean_long), ("fedflow_sample_mumbai_messy_2weeks.csv", messy_long), ("fedflow_sample_wide_15min.csv", wide)]
    for name, fn in jobs:
        p = os.path.join(HERE, name)
        d = fn(p)
        print(f"{name}: {len(d):,} rows, {os.path.getsize(p) / 1e6:.1f} MB")
