"""City data adapter: CSV -> validated, preprocessed `CityDataset` for the federated engine.

Pipeline (every step is reported, nothing is silently repaired):
  1. read CSV (long: timestamp, sensor, value  |  wide: timestamp + one column per sensor)
  2. map columns (auto-guessed, user-editable)
  3. parse + validate timestamps, sensor ids, flow values
  4. normalise timestamps to a fixed grid (detected or chosen interval, optional resampling)
  5. handle missing readings: short gaps are linearly interpolated, long gaps stay missing (NaN) and
     any training/evaluation window that touches them is excluded
  6. chronological train / validation / test split
  7. sensor -> zone mapping (explicit column, explicit mapping, or automatic clustering)

The result plugs into the same engine as PeMS08. Nothing here is specific to one city.
"""
from __future__ import annotations
import io
from dataclasses import dataclass, field, asdict
import numpy as np
import pandas as pd

from .data import CityDataset

MAX_ROWS = 4_000_000
TS_NAMES = ("timestamp", "time", "datetime", "date_time", "date", "ts", "recorded_at", "interval_start")
# Most specific first: a detector/approach id beats a junction id (several detectors share one junction).
SENSOR_NAMES = ("sensor_id", "sensor", "detector_id", "detector", "approach_id", "location_id", "id", "junction_id", "junction", "location")
FLOW_NAMES = ("flow", "count", "volume", "vehicle_count", "vehicles", "veh_count", "total", "veh", "traffic_count")
SPEED_NAMES = ("speed", "avg_speed", "mean_speed")
ZONE_NAMES = ("zone", "zone_id", "corridor", "agency", "area", "client")
JUNCTION_NAMES = ("junction_id", "junction", "intersection", "intersection_id")
APPROACH_NAMES = ("approach", "direction", "arm")
LAT_NAMES = ("lat", "latitude")
LON_NAMES = ("lon", "lng", "long", "longitude")


class AdapterError(ValueError):
    """Raised when the data cannot be turned into a dataset. Message is user-facing."""


@dataclass
class CityConfig:
    format: str = "long"                 # "long" | "wide"
    timestamp_col: str = ""
    sensor_col: str = ""                 # long format
    flow_col: str = ""                   # long format
    speed_col: str = ""                  # optional
    zone_col: str = ""                   # optional: zone / agency of each sensor
    junction_col: str = ""               # optional: groups approaches into a junction (signal planner)
    approach_col: str = ""               # optional: N/S/E/W label
    lat_col: str = ""
    lon_col: str = ""
    dayfirst: bool = True                # Indian CSVs are usually dd/mm/yyyy
    interval_min: int = 0                # 0 = detect from data
    resample_to_min: int = 0             # 0 = keep; otherwise sum counts into this interval
    max_gap_steps: int = 3               # gaps up to this many steps are linearly interpolated
    min_coverage: float = 0.5            # sensors with fewer observed readings are dropped
    train_frac: float = 0.7
    val_frac: float = 0.15
    zones_k: int = 4                     # automatic zones when no mapping is given
    zone_map: dict = field(default_factory=dict)   # {zone_name: [sensor ids]} (overrides zone_col)
    duplicate_policy: str = "mean"       # "mean" | "sum" | "first"

    @staticmethod
    def from_dict(d: dict) -> "CityConfig":
        base = CityConfig()
        for k, v in (d or {}).items():
            if hasattr(base, k):
                setattr(base, k, type(getattr(base, k))(v) if not isinstance(getattr(base, k), (dict, bool)) and v is not None else v)
        return base


# ------------------------------------------------------------------------------ reading + guessing
def read_csv(data: bytes | str) -> pd.DataFrame:
    if isinstance(data, str):
        data = data.encode("utf-8")
    try:
        df = pd.read_csv(io.BytesIO(data), nrows=MAX_ROWS + 1, sep=None, engine="python", encoding_errors="replace")
    except Exception as e:                                           # parser errors are user data problems
        raise AdapterError(f"Could not read the file as CSV: {e}")
    if len(df) > MAX_ROWS:
        raise AdapterError(f"File has more than {MAX_ROWS:,} rows. Split it by period or aggregate it first.")
    if df.shape[1] < 2 or len(df) == 0:
        raise AdapterError("CSV needs at least two columns (timestamp and a value) and one data row.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _pick(cols, names):
    low = {c.lower().replace(" ", "_"): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return ""


def guess_config(df: pd.DataFrame) -> CityConfig:
    cols = list(df.columns)
    cfg = CityConfig()
    cfg.timestamp_col = _pick(cols, TS_NAMES) or cols[0]
    cfg.sensor_col = _pick(cols, SENSOR_NAMES)
    cfg.flow_col = _pick(cols, FLOW_NAMES)
    cfg.speed_col = _pick(cols, SPEED_NAMES)
    cfg.zone_col = _pick(cols, ZONE_NAMES)
    cfg.junction_col = _pick(cols, JUNCTION_NAMES)
    cfg.approach_col = _pick(cols, APPROACH_NAMES)
    cfg.lat_col = _pick(cols, LAT_NAMES)
    cfg.lon_col = _pick(cols, LON_NAMES)
    cfg.dayfirst = not _looks_iso(df[cfg.timestamp_col]) if cfg.timestamp_col in df.columns else True
    if cfg.sensor_col and cfg.flow_col:
        cfg.format = "long"
    else:
        numeric = [c for c in cols if c != cfg.timestamp_col and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.5]
        cfg.format = "wide" if len(numeric) >= 2 and not cfg.sensor_col else "long"
        if cfg.format == "long" and not cfg.flow_col:
            cand = [c for c in numeric if c not in (cfg.speed_col, cfg.lat_col, cfg.lon_col)]
            cfg.flow_col = cand[0] if cand else ""
    return cfg


_ISO = r"^\s*\d{4}-\d{1,2}-\d{1,2}"


def _looks_iso(col: pd.Series) -> bool:
    v = col.dropna().astype(str).head(200)
    return len(v) > 0 and v.str.match(_ISO).mean() > 0.5


def parse_timestamps(col: pd.Series, dayfirst: bool) -> tuple[pd.Series, bool]:
    """ISO dates (2025-08-04 ...) are unambiguous and always parsed as year-month-day. pandas applies
    dayfirst=True to ISO strings too (2025-08-04 -> 8 April), so they are parsed separately; every other
    string uses the chosen day-first / month-first order."""
    had_tz = False

    def naive(p):
        nonlocal had_tz
        if getattr(p.dt, "tz", None) is not None:
            had_tz = True
            p = p.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        return p.astype("datetime64[ns]")

    if pd.api.types.is_datetime64_any_dtype(col):
        return naive(col), had_tz
    raw = col.astype(str).str.strip()
    iso = raw.str.match(_ISO)
    parts = []
    off = iso & raw.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True)
    if (iso & ~off).any():
        parts.append(naive(pd.to_datetime(raw[iso & ~off], errors="coerce", format="ISO8601")))
    if off.any():                                                    # explicit offsets: convert to IST
        parts.append(naive(pd.to_datetime(raw[off], errors="coerce", format="ISO8601", utc=True)))
    if (~iso).any():
        parts.append(naive(pd.to_datetime(raw[~iso], errors="coerce", dayfirst=dayfirst)))
    return pd.concat(parts).reindex(col.index), had_tz


def preview(df: pd.DataFrame, n: int = 8) -> dict:
    return {"columns": list(df.columns), "rows": int(len(df)),
            "head": df.head(n).astype(object).where(df.head(n).notna(), None).values.tolist()}


# ------------------------------------------------------------------------------ validation
def _to_long(df: pd.DataFrame, cfg: CityConfig):
    """Return long frame with columns ts, sid, flow, [speed], and metadata columns per sensor."""
    issues = {"errors": [], "warnings": []}
    for c in (cfg.timestamp_col,):
        if c not in df.columns:
            raise AdapterError(f"Timestamp column '{c}' not found.")
    if cfg.format == "wide":
        value_cols = [c for c in df.columns if c != cfg.timestamp_col and c not in (cfg.zone_col, cfg.lat_col, cfg.lon_col)]
        if len(value_cols) < 1:
            raise AdapterError("Wide format needs one column per sensor next to the timestamp.")
        long = df.melt(id_vars=[cfg.timestamp_col], value_vars=value_cols, var_name="sid", value_name="flow")
        long = long.rename(columns={cfg.timestamp_col: "ts"})
        meta = pd.DataFrame({"sid": value_cols})
    else:
        for c, label in ((cfg.sensor_col, "Sensor"), (cfg.flow_col, "Flow")):
            if not c or c not in df.columns:
                raise AdapterError(f"{label} column is not set or not found. Map it in the column mapping step.")
        long = df.rename(columns={cfg.timestamp_col: "ts", cfg.sensor_col: "sid", cfg.flow_col: "flow"})
        if cfg.speed_col and cfg.speed_col in df.columns and cfg.speed_col not in ("ts", "sid", "flow"):
            long = long.rename(columns={cfg.speed_col: "speed"})
        keep = ["ts", "sid", "flow"] + (["speed"] if "speed" in long.columns else [])
        extra = {}
        for key in ("zone_col", "junction_col", "approach_col", "lat_col", "lon_col"):
            col = getattr(cfg, key)
            if col and col in df.columns and col not in (cfg.timestamp_col, cfg.flow_col):
                extra[key] = col
        meta_src = df.rename(columns={cfg.sensor_col: "sid"})
        mcols = ["sid"] + [c for c in dict.fromkeys(extra.values()) if c != cfg.sensor_col]
        meta = meta_src[mcols].drop_duplicates("sid")
        meta = meta.rename(columns={v: k.replace("_col", "") for k, v in extra.items() if v != cfg.sensor_col})
        long = long[keep]
    long["sid"] = long["sid"].astype(str).str.strip()
    return long, meta, issues


def validate_and_prepare(df: pd.DataFrame, cfg: CityConfig) -> dict:
    """Run every check and, if the data is usable, return the cleaned wide matrix.
    Returns {report, grid(DataFrame T x N), sensors(DataFrame)}; report['ok'] says whether the dataset can be built."""
    long, meta, _ = _to_long(df, cfg)
    errors, warnings = [], []
    n_rows = int(len(long))

    # --- timestamps
    ts, had_tz = parse_timestamps(long["ts"], cfg.dayfirst)
    n_bad_ts = int(ts.isna().sum())
    if n_bad_ts == n_rows:
        raise AdapterError("No timestamp could be parsed. Check the timestamp column and the day-first setting.")
    if n_bad_ts:
        warnings.append(f"{n_bad_ts:,} rows have an unreadable timestamp and were dropped.")
    if had_tz:
        warnings.append("Timestamps carried a time zone; converted to Asia/Kolkata local time.")
    long["ts"] = ts

    # --- values
    flow = pd.to_numeric(long["flow"], errors="coerce")
    n_nonnum = int((flow.isna() & long["flow"].notna()).sum())
    if n_nonnum:
        warnings.append(f"{n_nonnum:,} flow values are not numbers and were treated as missing.")
    n_neg = int((flow < 0).sum())
    if n_neg:
        warnings.append(f"{n_neg:,} negative flow values were treated as missing.")
        flow = flow.where(flow >= 0)
    long["flow"] = flow
    if "speed" in long.columns:
        long["speed"] = pd.to_numeric(long["speed"], errors="coerce")
    long = long[long["ts"].notna()]
    long = long[long["sid"].ne("") & long["sid"].ne("nan")]
    n_empty_sid = n_rows - n_bad_ts - len(long)
    if n_empty_sid > 0:
        warnings.append(f"{n_empty_sid:,} rows have no sensor id and were dropped.")

    # --- interval
    uniq = np.sort(long["ts"].unique())
    if len(uniq) < 50:
        raise AdapterError(f"Only {len(uniq)} distinct timestamps found. A forecaster needs at least a few days of history.")
    deltas = np.diff(uniq).astype("timedelta64[s]").astype(int)
    detected = int(np.median(deltas) // 60)
    if detected <= 0:
        raise AdapterError("Could not detect a sampling interval (timestamps are less than a minute apart).")
    interval = cfg.interval_min or detected
    if 1440 % interval:
        raise AdapterError(f"Sampling interval of {interval} minutes does not divide a day evenly. Choose 1, 2, 5, 10, 15, 20, 30 or 60.")
    target = cfg.resample_to_min or interval
    if target % interval and target != interval:
        raise AdapterError(f"Cannot resample {interval}-minute data to {target} minutes.")
    if 1440 % target:
        raise AdapterError("Target interval must divide 24 hours.")
    off_grid = float(np.mean((np.diff(uniq).astype("timedelta64[s]").astype(int) % (interval * 60)) != 0))
    if off_grid > 0.01:
        warnings.append(f"{off_grid * 100:.1f}% of timestamp steps are not multiples of {interval} min; readings are snapped to the grid.")
    if detected != interval:
        warnings.append(f"Detected interval is {detected} min but {interval} min was chosen.")

    # --- duplicates
    dup = int(long.duplicated(["ts", "sid"]).sum())
    if dup:
        warnings.append(f"{dup:,} duplicate (timestamp, sensor) rows were combined using '{cfg.duplicate_policy}'.")
    agg = {"mean": "mean", "sum": "sum", "first": "first"}.get(cfg.duplicate_policy, "mean")

    # --- snap to grid, aggregate, resample
    long["ts"] = long["ts"].dt.floor(f"{interval}min")
    cols = {"flow": agg}
    if "speed" in long.columns:
        cols["speed"] = "mean"
    g = long.groupby(["ts", "sid"], sort=False).agg(cols)
    flow_w = g["flow"].unstack("sid")
    speed_w = g["speed"].unstack("sid") if "speed" in g.columns else None
    full = pd.date_range(flow_w.index.min().floor("D"), flow_w.index.max().ceil("D") - pd.Timedelta(minutes=interval), freq=f"{interval}min")
    flow_w = flow_w.reindex(full)
    if speed_w is not None:
        speed_w = speed_w.reindex(full)
    # trim leading/trailing rows with no data at all
    has = flow_w.notna().any(axis=1)
    first, last = has.idxmax(), has[::-1].idxmax()
    flow_w = flow_w.loc[first:last]
    if speed_w is not None:
        speed_w = speed_w.loc[first:last]
    if target != interval:
        k = target // interval
        flow_w = flow_w.resample(f"{target}min").sum(min_count=k)          # a bucket with any gap stays missing
        if speed_w is not None:
            speed_w = speed_w.resample(f"{target}min").mean()
        interval = target

    # --- coverage and sensors
    cov = flow_w.notna().mean()
    dropped = [str(c) for c in cov[cov < cfg.min_coverage].index]
    if dropped:
        warnings.append(f"{len(dropped)} sensor(s) have under {int(cfg.min_coverage * 100)}% coverage and were dropped: {', '.join(dropped[:6])}{' ...' if len(dropped) > 6 else ''}.")
        flow_w = flow_w.drop(columns=dropped)
        if speed_w is not None:
            speed_w = speed_w.drop(columns=[c for c in dropped if c in speed_w.columns])
    if flow_w.shape[1] < 2:
        raise AdapterError(f"Fewer than 2 usable sensors remain after dropping those under {int(cfg.min_coverage * 100)}% coverage "
                           f"({len(dropped)} dropped). Check the timestamp column, the date order (day-first or month-first) and the sampling interval.")

    # --- missing values: short gaps interpolated, long gaps stay NaN
    raw_missing = flow_w.isna().values                                     # kept for the data-quality charts
    n_before = int(raw_missing.sum())
    filled = flow_w.interpolate(limit=cfg.max_gap_steps, limit_area="inside", axis=0)
    n_interp = n_before - int(filled.isna().sum().sum())
    n_left = int(filled.isna().sum().sum())
    flow_w = filled
    miss_ratio = n_left / max(flow_w.size, 1)
    if n_interp:
        warnings.append(f"{n_interp:,} readings in gaps of at most {cfg.max_gap_steps} steps were linearly interpolated.")
    if miss_ratio > 0:
        warnings.append(f"{miss_ratio * 100:.1f}% of readings remain missing after interpolation. They are kept missing, and training windows touching them are excluded.")
    if miss_ratio > 0.3:
        errors.append("More than 30% of readings are missing. Fix or filter the data before training.")

    # --- outliers (flagged, not removed)
    vals = flow_w.values
    p99 = np.nanpercentile(vals, 99.9) if np.isfinite(vals).any() else 0
    med = np.nanmedian(vals) if np.isfinite(vals).any() else 0
    n_out = int(np.nansum(vals > 10 * p99)) if p99 > 0 else 0
    flat = [str(c) for c in flow_w.columns if flow_w[c].nunique(dropna=True) <= 1]
    if flat:
        warnings.append(f"{len(flat)} sensor(s) report a constant value (possibly stuck): {', '.join(flat[:5])}.")
    if n_out:
        warnings.append(f"{n_out} extreme values (over 10× the 99.9th percentile) found; check units.")

    # --- history length
    T = len(flow_w)
    spd = 1440 // interval
    days = T / spd
    if days < 3:
        errors.append(f"Only {days:.1f} days of data. At least 3 days are needed (7+ recommended, 4+ weeks ideal).")
    elif days < 14:
        warnings.append(f"Only {days:.1f} days of data. Results will be weak; 4+ weeks is recommended to capture weekly patterns.")
    t_train = int(T * cfg.train_frac); t_val = int(T * (cfg.train_frac + cfg.val_frac))
    if not (0.4 <= cfg.train_frac <= 0.9 and 0.05 <= cfg.val_frac <= 0.3 and cfg.train_frac + cfg.val_frac < 0.97):
        errors.append("Split fractions must satisfy 0.4 ≤ train ≤ 0.9, 0.05 ≤ validation ≤ 0.3 and train + validation < 0.97.")
    if interval > 15:
        warnings.append(f"Sampling interval is {interval} min: forecast horizons become {interval}, {3 * interval}, {6 * interval} and {12 * interval} min.")

    # --- sensor metadata
    sids = [str(c) for c in flow_w.columns]
    sensors = pd.DataFrame({"sensor_id": sids}).merge(meta.assign(sid=meta["sid"].astype(str)), left_on="sensor_id", right_on="sid", how="left").drop(columns=["sid"], errors="ignore")
    for c in ("zone", "junction", "approach", "lat", "lon"):
        if c not in sensors.columns:
            sensors[c] = np.nan
    stats = []
    for s in sids:
        x = flow_w[s]
        stats.append({"sensor_id": s, "coverage": float(x.notna().mean()), "mean": float(x.mean()), "p95": float(x.quantile(0.95)), "max": float(x.max())})
    sensors = sensors.merge(pd.DataFrame(stats), on="sensor_id")

    report = {
        "ok": not errors, "errors": errors, "warnings": warnings,
        "rows_read": n_rows, "rows_used": int(len(long)), "bad_timestamps": n_bad_ts, "duplicates": dup,
        "non_numeric": n_nonnum, "negative": n_neg,
        "sensors": len(sids), "sensors_dropped": dropped, "interval_min": interval, "detected_interval_min": detected,
        "steps": T, "steps_per_day": spd, "days": round(days, 2),
        "start": str(flow_w.index[0]) if T else None, "end": str(flow_w.index[-1]) if T else None,
        "missing_after_cleaning_pct": round(miss_ratio * 100, 3), "interpolated": n_interp,
        "split": {"train_steps": t_train, "val_steps": t_val - t_train, "test_steps": T - t_val,
                  "train_days": round(t_train / spd, 1), "val_days": round((t_val - t_train) / spd, 1), "test_days": round((T - t_val) / spd, 1)},
        "mean_flow": float(np.nanmean(vals)) if np.isfinite(vals).any() else None,
    }
    return {"report": report, "grid": flow_w, "speed": speed_w, "sensors": sensors, "t_train": t_train, "t_val": t_val,
            "raw_missing": raw_missing, "n_empty_sid": int(max(n_empty_sid, 0))}


# ------------------------------------------------------------------------------ zones
def assign_zones(sensors: pd.DataFrame, cfg: CityConfig) -> tuple[np.ndarray, list[str], str]:
    """Return (zone index per sensor, zone names, how). Priority: explicit map > zone column > automatic."""
    sids = sensors["sensor_id"].astype(str).tolist()
    if cfg.zone_map:
        lookup = {}
        for name, members in cfg.zone_map.items():
            for m in members:
                lookup[str(m)] = str(name)
        missing = [s for s in sids if s not in lookup]
        if missing:
            raise AdapterError(f"{len(missing)} sensor(s) are not assigned to any zone: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}.")
        names = list(dict.fromkeys(lookup[s] for s in sids))
        return np.array([names.index(lookup[s]) for s in sids]), names, "manual"
    if "zone" in sensors and sensors["zone"].notna().all():
        names = list(dict.fromkeys(sensors["zone"].astype(str)))
        return np.array([names.index(str(z)) for z in sensors["zone"]]), names, "column"
    return np.array([]), [], "auto"


def build_dataset(prep: dict, cfg: CityConfig, name: str = "city") -> tuple[CityDataset, np.ndarray, list[str], str]:
    """Turn a prepared frame into a CityDataset and a zone assignment (index per sensor)."""
    rep = prep["report"]
    if not rep["ok"]:
        raise AdapterError("Dataset has blocking errors: " + " ".join(rep["errors"]))
    grid, sensors = prep["grid"], prep["sensors"]
    coords = None
    if sensors["lat"].notna().all() and sensors["lon"].notna().all():
        coords = sensors[["lat", "lon"]].astype(float).values
    speed = prep["speed"].reindex(columns=grid.columns).values if prep["speed"] is not None else None
    ds = CityDataset(grid.values.astype(np.float64), interval_min=rep["interval_min"], first_weekday=int(grid.index[0].weekday()),
                     t_train=prep["t_train"], t_val=prep["t_val"], sensor_ids=sensors["sensor_id"].tolist(),
                     coords=coords, speed=speed, meta={"name": name, "start": rep["start"], "end": rep["end"]})
    zones, names, how = assign_zones(sensors, cfg)
    if how == "auto":
        k = max(2, min(cfg.zones_k, ds.N // 2 or 1))
        zones = ds.profile_zones(k)
        names = [f"Zone {i + 1}" for i in range(int(zones.max()) + 1)]
    _check_zones(zones, ds)
    return ds, zones, names, how


def _check_zones(zones: np.ndarray, ds: CityDataset):
    if len(zones) != ds.N:
        raise AdapterError("Zone assignment length does not match the number of sensors.")
    k = int(zones.max()) + 1
    if k < 2:
        raise AdapterError("At least 2 zones (federated clients) are required.")
    counts = np.bincount(zones, minlength=k)
    if (counts == 0).any():
        raise AdapterError("Every zone must contain at least one sensor.")
    # each client needs enough usable training windows
    for z in range(k):
        s, _ = ds.windows(np.where(zones == z)[0], 0, ds.t_train)
        if len(s) < 200:
            raise AdapterError(f"Zone {z + 1} has only {len(s)} usable training windows (needs 200+). Merge it with another zone or provide a longer history.")


def processed_csv(ds: CityDataset, zones: np.ndarray, names: list[str], start: str) -> str:
    """Cleaned, gridded long-format CSV of the processed dataset (what the engine actually trains on)."""
    ts = pd.date_range(pd.Timestamp(start), periods=ds.T, freq=f"{ds.interval_min}min")
    df = pd.DataFrame(ds.flow, index=ts, columns=ds.sensor_ids).rename_axis("timestamp").reset_index().melt(id_vars="timestamp", var_name="sensor_id", value_name="flow")
    zmap = {s: names[z] for s, z in zip(ds.sensor_ids, zones)}
    df["zone"] = df["sensor_id"].map(zmap)
    split = np.where(np.arange(ds.T) < ds.t_train, "train", np.where(np.arange(ds.T) < ds.t_val, "val", "test"))
    df["split"] = np.tile(split, ds.N)
    return df.sort_values(["timestamp", "sensor_id"]).to_csv(index=False)
