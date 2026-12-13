"""City workspaces: state, background training jobs, forecasts, digital twin and signal recommendations.

A workspace owns one dataset (PeMS08 benchmark, synthetic demo data, or an uploaded real CSV) and runs the
SAME federated engine (`fedflow.fl`) on it. Nothing here fabricates numbers: every metric comes from
executing the models on the held-out test period, and a failed job reports failure.
"""
from __future__ import annotations
import json
import os
import threading
import time
import traceback
import uuid
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import adapter, signals, quality
from .adapter import AdapterError, CityConfig
from .data import CityDataset, PeMS
from .demo_data import generate as generate_demo
from .fl import (FLConfig, run_federated, run_centralised, run_local_only, historical_average, last_value,
                 federated_normalisation, Client, metrics, gaussian_rdp_epsilon)
from .models import MODELS, HORIZONS, LAGS, flatten, unflatten, n_params

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS_DIR = os.path.join(HERE, "workspaces")
CITIES = {
    "usa": {"label": "USA Benchmark (PeMS08)", "kind": "benchmark"},
    "mumbai": {"label": "Mumbai (India Pilot)", "kind": "pilot"},
}
LIMITS = {"rounds": (1, 200), "local_steps": (1, 200), "batch": (16, 512)}


def _num(v, lo, hi, name, cast=float):
    try:
        v = cast(v)
    except (TypeError, ValueError):
        raise AdapterError(f"'{name}' must be a number.")
    if not (lo <= v <= hi):
        raise AdapterError(f"'{name}' must be between {lo} and {hi}.")
    return v


SAMPLES_DIR = os.path.join(HERE, "samples")


def is_sample_name(name: str) -> bool:
    return os.path.basename(str(name or "")).startswith("fedflow_sample_")


def sample_files() -> list[dict]:
    out = []
    if os.path.isdir(SAMPLES_DIR):
        for f in sorted(os.listdir(SAMPLES_DIR)):
            if f.startswith("fedflow_sample_") and f.endswith(".csv"):
                out.append({"name": f, "bytes": os.path.getsize(os.path.join(SAMPLES_DIR, f))})
    return out


# =============================================================================== jobs
class Job:
    def __init__(self, city: str, config: dict):
        self.id = uuid.uuid4().hex[:10]
        self.city, self.config = city, config
        self.status = "queued"          # queued | running | done | failed | cancelled
        self.error = None
        self.events: list[dict] = []
        self.result = None
        self.stop = False
        self.started = time.time()
        self.finished = None
        self.lock = threading.Lock()

    def emit(self, e: dict):
        with self.lock:
            e = {"seq": len(self.events), "t": round(time.time() - self.started, 2), **e}
            if len(self.events) < 20000:
                self.events.append(e)

    def public(self, since: int = 0) -> dict:
        with self.lock:
            return {"id": self.id, "city": self.city, "status": self.status, "error": self.error, "config": self.config,
                    "events": self.events[since:], "next": len(self.events),
                    "elapsed_s": round((self.finished or time.time()) - self.started, 1),
                    "result": self.result if self.status == "done" else None}


# =============================================================================== workspace
class Workspace:
    def __init__(self, city: str):
        self.city = city
        self.label = CITIES[city]["label"]
        self.kind = CITIES[city]["kind"]
        self.lock = threading.RLock()
        self.dir = os.path.join(WS_DIR, city)
        self.reset()
        self.jobs: dict[str, Job] = {}
        self.restore()

    def reset(self):
        self.raw: pd.DataFrame | None = None
        self.cfg: CityConfig | None = None
        self.prep = None
        self.ds: CityDataset | None = None
        self.zones: np.ndarray | None = None
        self.zone_names: list[str] = []
        self.zone_how = ""
        self.provenance = "none"        # none | benchmark | synthetic_demo | synthetic_sample | uploaded
        self.source_name = ""
        self.models: dict = {}          # method -> (model, params, mu, sd)
        self.result = None
        self.sensor_meta: pd.DataFrame | None = None
        self.quality: dict | None = None

    # ---------------------------------------------------------------- persistence of real uploads
    def restore(self):
        if self.kind == "benchmark":
            return
        up, cf = os.path.join(self.dir, "upload.csv"), os.path.join(self.dir, "config.json")
        if os.path.exists(up) and os.path.exists(cf):
            try:
                meta = json.load(open(cf))
                self.raw = adapter.read_csv(open(up, "rb").read())
                self.source_name = meta.get("source_name", "upload.csv")
                self.build(CityConfig.from_dict(meta["config"]), provenance=meta.get("provenance", "uploaded"), persist=False)
                self._restore_models()
            except Exception:                                # a broken saved file must not stop the server
                self.reset()

    def _persist(self, config: CityConfig):
        os.makedirs(self.dir, exist_ok=True)
        self.raw.to_csv(os.path.join(self.dir, "upload.csv"), index=False)
        json.dump({"config": asdict(config), "provenance": self.provenance, "source_name": self.source_name},
                  open(os.path.join(self.dir, "config.json"), "w"))

    # ---------------------------------------------------------------- persistence of trained models
    # Trained global models and the run's results are saved next to the workspace so Model comparison,
    # Digital twin and Signal engine keep working after the API restarts. They are only restored when the
    # dataset fingerprint (sensors, length, split, zones) is identical; any rebuild or zone change deletes them.
    def _fingerprint(self) -> str:
        import hashlib
        ds = self.ds
        h = hashlib.sha256()
        h.update(json.dumps([ds.T, ds.N, ds.t_train, ds.t_val, ds.interval_min, [str(x) for x in ds.sensor_ids], self.zone_names]).encode())
        h.update(np.asarray(self.zones, dtype=np.int64).tobytes())
        h.update(np.nan_to_num(ds.flow[:: max(1, ds.T // 500)], nan=-1).astype(np.float32).tobytes())
        return h.hexdigest()[:16]

    def _drop_models(self):
        for f in ("models.npz", "result.json"):
            p = os.path.join(self.dir, f)
            if os.path.exists(p):
                os.remove(p)

    def _save_models(self, model_name: str):
        os.makedirs(self.dir, exist_ok=True)
        arrs = {"__fingerprint": np.array(self._fingerprint()), "__model": np.array(model_name)}
        for m, (_, p, mu, sd) in self.models.items():
            arrs[f"{m}__params"] = flatten(p)
            arrs[f"{m}__norm"] = np.array([mu, sd], dtype=np.float64)
        np.savez(os.path.join(self.dir, "models.npz"), **arrs)
        json.dump(self.result, open(os.path.join(self.dir, "result.json"), "w"))

    def _restore_models(self):
        mp, rp = os.path.join(self.dir, "models.npz"), os.path.join(self.dir, "result.json")
        if self.ds is None or not (os.path.exists(mp) and os.path.exists(rp)):
            return False
        try:
            z = np.load(mp, allow_pickle=False)
            if str(z["__fingerprint"]) != self._fingerprint():
                return False
            name = str(z["__model"])
            model = MODELS[name]()
            like = model.init(0)
            models = {}
            for key in z.files:
                if key.endswith("__params"):
                    m = key[: -len("__params")]
                    mu, sd = z[f"{m}__norm"]
                    models[m] = (model, unflatten(z[key], like), float(mu), float(sd))
            self.models = models
            self.result = json.load(open(rp))
            self.result.setdefault("restored_from_disk", True)
            return True
        except Exception:
            self.models, self.result = {}, None
            return False

    # ---------------------------------------------------------------- data steps
    def load_benchmark(self):
        with self.lock:
            if self.ds is not None:
                return
            ds = PeMS(os.path.join(HERE, "data/pems08.npz"), os.path.join(HERE, "data/distance.csv"))
            self.ds, self.provenance, self.source_name = ds, "benchmark", "PeMS08 (Caltrans District 8, 2016)"
            self.zones = ds.zones(8)
            self.zone_names = [f"Zone {i + 1}" for i in range(int(self.zones.max()) + 1)]
            self.zone_how = "spectral clustering of the road graph"
            self.sensor_meta = pd.DataFrame({"sensor_id": [str(i) for i in range(ds.N)], "junction": [None] * ds.N, "approach": [None] * ds.N})
            self.cfg = CityConfig()
            self.prep = {"report": {"ok": True, "errors": [], "warnings": ["Benchmark data: 5-minute flow from 170 California loop detectors (read-only)."],
                                    "sensors": ds.N, "interval_min": 5, "steps": ds.T, "steps_per_day": ds.steps_per_day, "days": round(ds.T / 288, 1),
                                    "start": "2016-07-01 00:00:00", "end": "2016-08-31 23:55:00", "missing_after_cleaning_pct": 0.0,
                                    "split": {"train_days": 43, "val_days": 7, "test_days": round((ds.T - ds.t_val) / 288, 1)}}}
            self.quality = quality.profile(ds.flow, [str(i) for i in range(ds.N)], "2016-07-01", 5, ds.t_train, ds.t_val, report=None)
            self._restore_models()

    def set_raw(self, raw: pd.DataFrame, source_name: str):
        with self.lock:
            self.raw, self.source_name = raw, source_name
            self.prep = self.ds = self.zones = None
            self.models, self.result, self.quality = {}, None, None
            self._drop_models()

    def validate(self, cfg: CityConfig) -> dict:
        if self.raw is None:
            raise AdapterError("Upload a CSV or load the demo data first.")
        prep = adapter.validate_and_prepare(self.raw, cfg)
        return prep

    def build(self, cfg: CityConfig, provenance: str = "uploaded", persist: bool = True) -> dict:
        if self.kind == "benchmark":
            raise AdapterError("The USA benchmark is read-only.")
        with self.lock:
            prep = self.validate(cfg)
            ds, zones, names, how = adapter.build_dataset(prep, cfg, self.city)
            if provenance == "uploaded" and is_sample_name(self.source_name):
                provenance = "synthetic_sample"                         # shipped sample files are synthetic: say so
            self.cfg, self.prep, self.ds, self.zones, self.zone_names, self.zone_how = cfg, prep, ds, zones, names, how
            self.provenance = provenance
            self.models, self.result = {}, None
            self.sensor_meta = prep["sensors"]
            self.quality = self.quality_of(prep)
            if persist:
                self._persist(cfg)
                self._drop_models()
        return self.summary()

    def set_zones(self, zone_map: dict | None = None, k: int | None = None):
        with self.lock:
            if self.ds is None:
                raise AdapterError("Build the dataset first.")
            if self.kind == "benchmark":
                raise AdapterError("The USA benchmark zones are fixed (8 road-graph zones).")
            cfg = self.cfg
            if zone_map:
                cfg.zone_map = {str(a): [str(x) for x in b] for a, b in zone_map.items() if b}
            else:
                cfg.zone_map = {}
                cfg.zone_col = ""
                if k:
                    cfg.zones_k = int(_num(k, 2, max(2, self.ds.N // 2), "zones", int))
            sens = self.sensor_meta.copy()
            if cfg.zone_map:
                zones, names, how = adapter.assign_zones(sens, cfg)
            else:
                sens["zone"] = np.nan
                zones, names, how = adapter.assign_zones(sens, cfg)
                if how == "auto":
                    zones = self.ds.profile_zones(max(2, min(cfg.zones_k, self.ds.N // 2)))
                    names = [f"Zone {i + 1}" for i in range(int(zones.max()) + 1)]
            adapter._check_zones(zones, self.ds)
            self.zones, self.zone_names, self.zone_how = zones, names, how
            self.models, self.result = {}, None
            if self.provenance != "benchmark":
                self._persist(cfg)
                self._drop_models()
        return self.summary()

    def load_demo(self, force: bool = False) -> dict:
        if self.kind == "benchmark":
            raise AdapterError("Demo data is only for the India Pilot workspace.")
        if self.provenance == "uploaded" and not force:
            raise AdapterError("Real uploaded data is loaded. Remove it first to switch to synthetic demo data.")
        df = generate_demo()
        csv = df.to_csv(index=False, float_format="%g").encode()
        self.set_raw(adapter.read_csv(csv), "mumbai_demo_synthetic.csv")
        cfg = adapter.guess_config(self.raw)
        return self.build(cfg, provenance="synthetic_demo")

    def clear(self):
        with self.lock:
            for f in ("upload.csv", "config.json", "models.npz", "result.json"):
                p = os.path.join(self.dir, f)
                if os.path.exists(p):
                    os.remove(p)
            self.reset()

    @staticmethod
    def quality_of(prep: dict) -> dict:
        g = prep["grid"]
        return quality.profile(g.values.astype(float), [str(c) for c in g.columns], g.index[0] if len(g) else None,
                               prep["report"]["interval_min"], prep["t_train"], prep["t_val"], prep.get("raw_missing"), prep["report"])

    # ---------------------------------------------------------------- views
    def summary(self) -> dict:
        ds = self.ds
        out = {"city": self.city, "label": self.label, "kind": self.kind, "provenance": self.provenance, "source": self.source_name,
               "has_data": ds is not None, "has_raw": self.raw is not None,
               "data_label": {"benchmark": "Benchmark data: real California detectors (PeMS08)",
                              "synthetic_demo": "SYNTHETIC DEMONSTRATION DATA. Not real Mumbai readings.",
                              "synthetic_sample": "SYNTHETIC SAMPLE FILE shipped with FedFlow. Not real Mumbai readings.",
                              "uploaded": "Uploaded dataset (provided by you; not verified by FedFlow)",
                              "none": "No dataset loaded"}[self.provenance]}
        if ds is None:
            return out
        rep = self.prep["report"]
        out.update({"report": rep, "interval_min": ds.interval_min, "sensors": ds.N, "steps": ds.T, "t_train": ds.t_train, "t_val": ds.t_val,
                    "zone_how": self.zone_how, "zones": self.zone_table(), "horizons": [f"+{h * ds.interval_min} min" for h in HORIZONS],
                    "config": asdict(self.cfg) if self.cfg else None, "has_graph": ds.dist is not None, "has_coords": ds.coords is not None,
                    "trained": sorted(self.models), "charts": self.charts(),
                    "sensor_table": self.sensor_table(), "map": self.map_geometry(),
                    "last_run": None if not self.result else {"finished_at": self.result.get("finished_at"), "restored": bool(self.result.get("restored_from_disk")),
                                                               "fedavg_mae": self.result["methods"].get("fedavg", {}).get("avg", {}).get("mae")}})
        return out

    def zone_table(self) -> list[dict]:
        ds = self.ds
        out = []
        for z, name in enumerate(self.zone_names):
            idx = np.where(self.zones == z)[0]
            s, _ = ds.windows(idx, 0, ds.t_train)
            out.append({"zone": z, "name": name, "sensors": [str(ds.sensor_ids[i]) for i in idx], "n_sensors": int(len(idx)),
                        "train_windows": int(len(s)), "raw_kb_per_day": round(len(idx) * ds.steps_per_day * 4 / 1024, 1)})
        return out

    def sensor_table(self) -> list[dict]:
        ds = self.ds
        pos = ds.layout()
        rows = []
        for i, sid in enumerate(ds.sensor_ids):
            x = ds.flow[: ds.t_train, i]
            m = self.sensor_meta.iloc[i] if self.sensor_meta is not None and len(self.sensor_meta) == ds.N else None
            rows.append({"id": str(sid), "zone": int(self.zones[i]), "mean": round(float(np.nanmean(x)), 1), "p95": round(float(np.nanpercentile(x, 95)), 1),
                         "coverage": round(float(np.isfinite(ds.flow[:, i]).mean()), 3), "x": round(float(pos[i, 0]), 4), "y": round(float(pos[i, 1]), 4),
                         "junction": None if m is None or pd.isna(m.get("junction", np.nan)) else str(m["junction"]),
                         "approach": None if m is None or pd.isna(m.get("approach", np.nan)) else str(m["approach"]),
                         "lat": None if ds.coords is None else round(float(ds.coords[i, 0]), 5),
                         "lon": None if ds.coords is None else round(float(ds.coords[i, 1]), 5)})
        return rows

    def map_geometry(self) -> dict:
        """Lines and junction glyphs for the sensor map. Road graph edges when the dataset has one; otherwise
        junctions (from the junction column) chained along each zone's corridor; otherwise nearest neighbours.
        Geometry is for display only and is labelled as such in the UI."""
        ds = self.ds
        pos = ds.layout()
        out = {"edges": [], "junctions": [], "corridors": [], "kind": "none",
               "bbox": None if ds.coords is None else [round(float(v), 5) for v in (*ds.coords.min(0), *ds.coords.max(0))]}
        if ds.dist is not None:
            out["kind"] = "road_graph"
            out["edges"] = [[int(f), int(t)] for f, t in ds.dist[["from", "to"]].itertuples(index=False) if int(f) < ds.N and int(t) < ds.N]
            return out
        meta = self.sensor_meta if self.sensor_meta is not None and len(self.sensor_meta) == ds.N else None
        groups: dict[str, list[int]] = {}
        if meta is not None and "junction" in meta:
            for i in range(ds.N):
                j = meta.iloc[i]["junction"]
                if j is not None and not pd.isna(j):
                    groups.setdefault(str(j), []).append(i)
        if groups:
            out["kind"] = "junctions"
            for j, idx in groups.items():
                c = pos[idx].mean(0)
                out["junctions"].append({"id": j, "x": round(float(c[0]), 4), "y": round(float(c[1]), 4), "zone": int(np.bincount(self.zones[idx]).argmax()), "sensors": idx})
            for z in range(len(self.zone_names)):
                js = [j for j in out["junctions"] if j["zone"] == z]
                if len(js) < 2:
                    continue
                pts = np.array([[j["x"], j["y"]] for j in js])
                # order along the corridor's main axis (first principal component)
                d = pts - pts.mean(0)
                axis = np.linalg.svd(d, full_matrices=False)[2][0] if len(pts) > 1 else np.array([1.0, 0.0])
                order = np.argsort(d @ axis)
                out["corridors"].append({"zone": z, "path": [[float(pts[o, 0]), float(pts[o, 1])] for o in order]})
            return out
        out["kind"] = "nearest"
        for z in range(len(self.zone_names)):
            idx = np.where(self.zones == z)[0]
            for a in idx:
                d = np.linalg.norm(pos[idx] - pos[a], axis=1)
                for b in idx[np.argsort(d)[1:3]]:
                    if a < b or a not in idx[np.argsort(np.linalg.norm(pos[idx] - pos[b], axis=1))[1:3]]:
                        out["edges"].append([int(a), int(b)])
        return out

    def charts(self) -> dict:
        """Dataset statistics for dashboards: average day per zone, daily totals, missing-data map."""
        ds = self.ds
        spd = ds.steps_per_day
        tod = np.arange(ds.T) % spd
        prof = []
        for z in range(len(self.zone_names)):
            idx = np.where(self.zones == z)[0]
            x = ds.flow[:, idx]
            per_sensor_mean = np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=1)       # mean over zone sensors at each step
            prof.append([round(float(np.nanmean(per_sensor_mean[tod == s])), 2) if np.isfinite(per_sensor_mean[tod == s]).any() else None for s in range(spd)])
        days = ds.T // spd
        daily = []
        for d in range(days):
            seg = ds.flow[d * spd:(d + 1) * spd]
            daily.append({"day": d, "dow": int((ds.first_weekday + d) % 7), "total": round(float(np.nansum(seg)), 0),
                          "missing_pct": round(float(np.isnan(seg).mean() * 100), 2), "split": "train" if (d + 1) * spd <= ds.t_train else "test" if d * spd >= ds.t_val else "val"})
        return {"daily_profile": {"step_min": ds.interval_min, "zones": prof, "names": self.zone_names}, "daily": daily}

    # ---------------------------------------------------------------- training
    def start_training(self, body: dict) -> Job:
        if self.ds is None:
            raise AdapterError("No dataset is built yet. Load data and build the workspace first.")
        if any(j.status in ("queued", "running") for j in self.jobs.values()):
            raise AdapterError("A training job is already running for this workspace.")
        model = str(body.get("model", "gru"))
        if model not in MODELS:
            raise AdapterError("Unknown model.")
        rounds_lo, rounds_hi = LIMITS["rounds"]
        if self.kind == "benchmark":
            rounds_hi = 30                                              # keep the demo responsive
        cfg = {"model": model,
               "rounds": _num(body.get("rounds", 15), rounds_lo, rounds_hi, "rounds", int),
               "local_steps": _num(body.get("local_steps", 25), *LIMITS["local_steps"], "local steps", int),
               "batch": _num(body.get("batch", 128), *LIMITS["batch"], "batch", int),
               "lr": _num(body.get("lr", 3e-3), 1e-5, 0.1, "learning rate"),
               "mu": _num(body.get("mu", 0.01), 0, 10, "FedProx mu"),
               "dropout": _num(body.get("dropout", 0.0), 0, 0.9, "dropout"),
               "clip": _num(body.get("clip", 0.0), 0, 1000, "clip"),
               "noise": _num(body.get("noise", 0.0), 0, 50, "noise"),
               "secure_agg": bool(body.get("secure_agg", True)),
               "seed": _num(body.get("seed", 0), 0, 10 ** 6, "seed", int),
               "pace_ms": _num(body.get("pace_ms", 0), 0, 3000, "pace", int),
               "methods": [m for m in body.get("methods", ["fedavg", "fedprox", "local", "central"]) if m in ("fedavg", "fedprox", "local", "central")]}
        if "fedavg" not in cfg["methods"]:
            cfg["methods"].insert(0, "fedavg")                          # global model is needed for forecasts
        if cfg["noise"] > 0 and cfg["clip"] <= 0:
            raise AdapterError("Differential-privacy noise needs a clipping norm greater than 0.")
        job = Job(self.city, cfg)
        self.jobs[job.id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def _run(self, job: Job):
        job.status = "running"
        cfg = job.config
        ds, zones = self.ds, self.zones
        try:
            model = MODELS[cfg["model"]]()
            k = int(zones.max()) + 1
            allsens = np.arange(ds.N)
            res = {"meta": {}, "methods": {}}
            dim = flatten(model.init(0)).size
            raw_bytes = sum(int(ds.t_train * (zones == z).sum() * ds.n_features * 4) for z in range(k))
            res["meta"] = {"city": self.city, "provenance": self.provenance, "data_label": self.summary()["data_label"], "sensors": ds.N, "zones": k,
                           "interval_min": ds.interval_min, "model": cfg["model"], "params": int(dim), "bytes_per_update": int(dim * 4),
                           "train_steps": ds.t_train, "test_steps": ds.T - ds.t_val, "zone_names": self.zone_names, "config": cfg,
                           "train_windows": int(sum(len(ds.windows(np.where(zones == z)[0], 0, ds.t_train)[0]) for z in range(k))),
                           "test_windows": int(len(ds.windows(allsens, ds.t_val, ds.T, 6)[0])), "raw_bytes_centralised": raw_bytes,
                           "horizon_labels": [f"{h * ds.interval_min}min" for h in HORIZONS],
                           "privacy": {"clip": cfg["clip"], "noise": cfg["noise"], "secure_agg": cfg["secure_agg"],
                                       "dp_epsilon": None if cfg["noise"] <= 0 else round(gaussian_rdp_epsilon(cfg["noise"], cfg["rounds"]), 2),
                                       "note": "Client-level DP with an RDP accountant when noise > 0. Pairwise-mask secure aggregation is a simulation of the protocol on one machine. Model updates are not a formal privacy guarantee for the underlying readings."}}
            job.emit({"type": "start", "dataset": self.provenance, "clients": k, "params": int(dim), "rounds": cfg["rounds"], "methods": cfg["methods"]})

            def fl_cfg(strategy):
                return FLConfig(model=cfg["model"], strategy=strategy, rounds=cfg["rounds"], local_steps=cfg["local_steps"], batch=cfg["batch"],
                                lr=cfg["lr"], mu=cfg["mu"], clip=cfg["clip"], noise=cfg["noise"], dropout=cfg["dropout"],
                                secure_agg=cfg["secure_agg"], seed=cfg["seed"])

            order = [m for m in ("fedavg", "fedprox") if m in cfg["methods"]]
            for strat in order:
                job.emit({"type": "phase", "method": strat, "label": "FedAvg" if strat == "fedavg" else "FedProx"})
                t0 = time.time()
                paused = [0.0]

                def on_event(e, s=strat):
                    job.emit({"method": s, **e})
                    # optional demo pacing: the engine waits between rounds so every stage can be followed live.
                    # It changes wall-clock time only; the numerical result is identical (tested).
                    if cfg["pace_ms"] and e.get("type") == "round_end" and not job.stop:
                        time.sleep(cfg["pace_ms"] / 1000)
                        paused[0] += cfg["pace_ms"] / 1000
                gp, (mu, sd), clients, hist = run_federated(
                    ds, zones, model, fl_cfg(strat), log=None, on_event=on_event, should_stop=lambda: job.stop)
                if job.stop:
                    job.status, job.finished = "cancelled", time.time()
                    job.emit({"type": "cancelled"})
                    return
                dur = time.time() - t0 - paused[0]                         # demo pacing is not counted
                self.models[strat] = (model, gp, mu, sd)
                entry = self._eval_entry([(allsens, gp, mu, sd)], model)
                entry.update({"label": "FedAvg" if strat == "fedavg" else "FedProx", "federated": True, "rounds": len(hist),
                              "bytes_up": hist[-1]["bytes_up"], "bytes_total": hist[-1]["bytes_up"] * 2,   # uplink + equal downlink
                              "duration_s": round(dur, 2), "dataset_windows": res["meta"]["train_windows"],
                              "history": [{"round": h["round"], "val_mae": h["val_mae"], "val_rmse": h["val_rmse"], "loss": h["loss"], "clients": len(h["clients"])} for h in hist],
                              "per_zone": self._per_zone(model, gp, mu, sd), "per_sensor": self._per_sensor(model, gp, mu, sd)})
                res["methods"][strat] = entry
                job.emit({"type": "method_done", "method": strat, "mae": entry["avg"]["mae"]})

            if "local" in cfg["methods"]:
                job.emit({"type": "phase", "method": "local", "label": "Local-only (no collaboration)"})
                t0 = time.time()
                loc = run_local_only(ds, zones, model, fl_cfg("fedavg"))
                sets = [(np.where(zones == z)[0], p, m, s) for z, (p, (m, s)) in loc.items()]
                entry = self._eval_entry(sets, model)
                pz = {}
                for z, (p, (m, s)) in loc.items():
                    pz[self.zone_names[z]] = self._zone_eval(model, p, m, s, np.where(zones == z)[0])
                entry.update({"label": "Local-only", "federated": False, "rounds": 0, "bytes_up": 0, "bytes_total": 0, "duration_s": round(time.time() - t0, 2),
                              "dataset_windows": res["meta"]["train_windows"], "per_zone": pz})
                res["methods"]["local"] = entry
                job.emit({"type": "method_done", "method": "local", "mae": entry["avg"]["mae"]})

            if "central" in cfg["methods"]:
                job.emit({"type": "phase", "method": "central", "label": "Centralised (pools raw data; no privacy)"})
                t0 = time.time()
                p, (m, s) = run_centralised(ds, zones, model, fl_cfg("fedavg"), log=None)
                entry = self._eval_entry([(allsens, p, m, s)], model)
                entry.update({"label": "Centralised benchmark", "federated": False, "rounds": 0, "bytes_up": raw_bytes, "bytes_total": raw_bytes,
                              "duration_s": round(time.time() - t0, 2), "dataset_windows": res["meta"]["train_windows"],
                              "per_zone": self._per_zone(model, p, m, s)})
                res["methods"]["central"] = entry
                job.emit({"type": "method_done", "method": "central", "mae": entry["avg"]["mae"]})

            res["baselines"] = {"historical_average": historical_average(ds, allsens), "last_value": last_value(ds, allsens)}
            res["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.result = res
            try:
                self._save_models(cfg["model"])
            except Exception:                                              # saving is a convenience; never fail the run
                traceback.print_exc()
            job.result = res
            job.status, job.finished = "done", time.time()
            job.emit({"type": "done"})
        except Exception as e:                                             # report failure; never show a successful round
            job.status, job.finished = "failed", time.time()
            job.error = f"{type(e).__name__}: {e}"
            job.emit({"type": "failed", "error": job.error})
            traceback.print_exc()

    # ---------------------------------------------------------------- evaluation helpers
    def _collect(self, model, sets, t0, t1, stride):
        ds = self.ds
        P, Tr = [], []
        for sens, p, mu, sd in sets:
            s, t = ds.windows(sens, t0, t1, stride)
            for i in range(0, len(s), 8192):
                lags, y, tod, we = ds.batch(s[i:i + 8192], t[i:i + 8192], mu, sd)
                yh, _ = model.forward(p, model.featurize(lags, tod, we))
                P.append(yh * sd + mu); Tr.append(y * sd + mu)
        return np.concatenate(P), np.concatenate(Tr)

    def _eval_entry(self, sets, model) -> dict:
        P, Tr = self._collect(model, sets, self.ds.t_val, self.ds.T, 6)
        return metrics(P, Tr, self.ds.interval_min)

    def _zone_eval(self, model, p, mu, sd, sens):
        m = self._eval_entry([(sens, p, mu, sd)], model)
        return {"mae": m["avg"]["mae"], "rmse": m["avg"]["rmse"], "mape": m["avg"]["mape"], "sensors": int(len(sens))}

    def _per_zone(self, model, p, mu, sd):
        return {self.zone_names[z]: self._zone_eval(model, p, mu, sd, np.where(self.zones == z)[0]) for z in range(len(self.zone_names))}

    def _per_sensor(self, model, p, mu, sd):
        out = {}
        for i, sid in enumerate(self.ds.sensor_ids):
            try:
                out[str(sid)] = round(self._zone_eval(model, p, mu, sd, np.array([i]))["mae"], 3)
            except ValueError:
                out[str(sid)] = None                                        # sensor has no complete test window
        return out

    # ---------------------------------------------------------------- forecasting
    def _model(self, method="fedavg"):
        if method not in self.models:
            raise AdapterError("Train a model first (the federated global model is used for forecasts).")
        return self.models[method]

    def predict_at(self, method: str, t: int, sensors: np.ndarray | None = None):
        """Forecast made with data up to (not including) step t. Returns (preds (S,4) in flow units, ok mask)."""
        ds = self.ds
        model, p, mu, sd = self._model(method)
        sensors = np.arange(ds.N) if sensors is None else sensors
        lag_idx = t + np.arange(-LAGS, 0)
        raw = ds.flow[lag_idx][:, sensors].T                               # (S, 12)
        ok = np.isfinite(raw).all(axis=1)
        raw = np.where(np.isfinite(raw), raw, mu)
        tod, we = ds.time_feats(np.full(len(sensors), t - 1))
        yh, _ = model.forward(p, model.featurize((raw - mu) / sd, tod, we))
        return np.maximum(yh * sd + mu, 0), ok

    def _ts(self, i: int) -> str:
        return str(pd.Timestamp(self.prep["report"]["start"]) + pd.Timedelta(minutes=int(i) * self.ds.interval_min)) if self.prep["report"].get("start") else str(i)

    def twin(self, t: int | None, method="fedavg") -> dict:
        """Snapshot of the network: observed demand now, predicted demand at +5/+15/+30/+60 min."""
        ds = self.ds
        t = self._clamp_t(t)
        pred, ok = self.predict_at(method, t)
        cap = np.nanpercentile(ds.flow[: ds.t_train], 95, axis=0)           # each sensor's own busy level
        cur = np.nanmean(ds.flow[t - 3:t], axis=0)
        mode = "live_latest" if t >= ds.T else "historical_replay"
        phase = "train" if t <= ds.t_train else "validation" if t <= ds.t_val else "test (held out)"
        nodes = []
        for i, sid in enumerate(ds.sensor_ids):
            row = {"id": str(sid), "zone": int(self.zones[i]), "observed": None if not np.isfinite(cur[i]) else round(float(cur[i]), 1),
                   "capacity_ref": round(float(cap[i]), 1), "forecast": [round(float(v), 1) for v in pred[i]], "forecast_ok": bool(ok[i])}
            row["index_now"] = None if row["observed"] is None else round(row["observed"] / max(cap[i], 1e-9), 3)
            row["index_h"] = [round(float(v) / max(cap[i], 1e-9), 3) for v in pred[i]]
            truth = []
            for h in HORIZONS:
                j = t + h - 1
                truth.append(None if j >= ds.T or not np.isfinite(ds.flow[j, i]) else round(float(ds.flow[j, i]), 1))
            row["truth"] = truth
            nodes.append(row)
        return {"t": int(t), "time": self._ts(t), "mode": mode, "phase": phase, "horizons": [f"+{h * ds.interval_min} min" for h in HORIZONS],
                "max_t": int(ds.T), "min_t": LAGS, "t_val": int(ds.t_val), "t_train": int(ds.t_train), "steps_per_day": ds.steps_per_day,
                "provenance": self.provenance, "nodes": nodes, "method": method,
                "legend": {"observed": "Measured in the dataset", "historical_replay": "Replay of past data: the model only sees data before the time shown",
                           "forecast": "Model prediction", "index": "Flow relative to each sensor's own 95th percentile in training (a data-derived reference, not road capacity)"}}

    def _clamp_t(self, t):
        ds = self.ds
        t = ds.T if t is None else int(t)
        return int(min(max(t, LAGS), ds.T))

    def series(self, sensor: str, t0: int, t1: int, horizon_idx: int, method="fedavg") -> dict:
        ds = self.ds
        if str(sensor) not in map(str, ds.sensor_ids):
            raise AdapterError("Unknown sensor.")
        i = [str(x) for x in ds.sensor_ids].index(str(sensor))
        t0 = max(self._clamp_t(t0), LAGS); t1 = min(int(t1), ds.T)
        h = HORIZONS[int(horizon_idx)]
        ts_ = np.arange(t0, t1 - h + 1)
        if len(ts_) == 0:
            raise AdapterError("Empty time range.")
        model, p, mu, sd = self._model(method)
        lag_idx = ts_[:, None] + np.arange(-LAGS, 0)[None, :]
        raw = ds.flow[lag_idx, i]
        ok = np.isfinite(raw).all(axis=1)
        raw = np.where(np.isfinite(raw), raw, mu)
        tod, we = ds.time_feats(ts_ - 1)
        yh, _ = model.forward(p, model.featurize((raw - mu) / sd, tod, we))
        pred = np.maximum(yh * sd + mu, 0)[:, int(horizon_idx)]
        truth = ds.flow[ts_ + h - 1, i]
        return {"sensor": str(sensor), "horizon": f"+{h * ds.interval_min} min", "t": ts_.tolist(), "time0": self._ts(int(ts_[0] + h - 1)),
                "predicted": [None if not o else round(float(v), 1) for v, o in zip(pred, ok)],
                "observed": [None if not np.isfinite(v) else round(float(v), 1) for v in truth], "t_val": int(ds.t_val),
                "note": "Each predicted point at target time T was made h minutes earlier using only data before then."}

    def signals(self, t: int | None, horizon_idx: int = 1, lanes: float = 1.0, fixed_cycle: int = 120, method="fedavg") -> dict:
        ds = self.ds
        t = self._clamp_t(t)
        pred, ok = self.predict_at(method, t)
        to_vph = 60.0 / ds.interval_min
        cur = np.nanmean(ds.flow[t - 3:t], axis=0)
        h = HORIZONS[int(horizon_idx)]
        meta = self.sensor_meta if self.sensor_meta is not None and len(self.sensor_meta) == ds.N else None
        groups: dict[str, list[int]] = {}
        for i in range(ds.N):
            j = None if meta is None or "junction" not in meta else meta.iloc[i]["junction"]
            groups.setdefault(str(j) if j is not None and not pd.isna(j) else f"single:{ds.sensor_ids[i]}", []).append(i)
        out = []
        for g, idx in groups.items():
            single = len(idx) == 1
            if single:                                                     # one detector: assume a four-way junction, one direction carries 1/4
                i = idx[0]
                q_cur = [cur[i] * to_vph / 4] * 4; q_pred = [pred[i, int(horizon_idx)] * to_vph / 4] * 4; labels = ["N", "S", "E", "W"]
                truth_j = t + h - 1
                actual = [ds.flow[truth_j, i] * to_vph / 4] * 4 if truth_j < ds.T and np.isfinite(ds.flow[truth_j, i]) else None
                name = str(ds.sensor_ids[i])
            else:
                labels = [str(meta.iloc[i]["approach"]) if meta is not None and not pd.isna(meta.iloc[i]["approach"]) else "" for i in idx]
                q_cur = [cur[i] * to_vph for i in idx]; q_pred = [pred[i, int(horizon_idx)] * to_vph for i in idx]
                truth_j = t + h - 1
                actual = [ds.flow[truth_j, i] * to_vph for i in idx] if truth_j < ds.T and all(np.isfinite(ds.flow[truth_j, i]) for i in idx) else None
                name = g
            if any(not np.isfinite(v) for v in q_cur + q_pred):
                continue
            rec = signals.junction_plan(q_cur, q_pred, actual or q_pred, labels, lanes=lanes, scored_on="observed demand" if actual else "forecast demand (no future data yet)", fixed_cycle=fixed_cycle)
            rec.update({"junction": name, "zone": self.zone_names[int(self.zones[idx[0]])], "assumed_four_way": single})
            out.append(rec)
        mean_change = float(np.mean([r["delay_change_pct"] for r in out])) if out else 0.0
        return {"t": t, "time": self._ts(t), "horizon": f"+{h * ds.interval_min} min", "junctions": out, "mean_delay_change_pct": round(mean_change, 1),
                "assumptions": {"phases": 2, "lost_time_s": signals.LOST, "saturation_vph_per_lane": signals.SAT_PER_LANE, "lanes_per_approach": lanes,
                                "fixed_cycle_s": fixed_cycle, "delay_model": "HCM 2000 uniform + incremental delay, 15-min analysis period",
                                "single_detector_rule": "a sensor without junction metadata is treated as a four-way junction where one direction carries a quarter of its flow"},
                "label": "SIMULATED recommendations. Not validated with traffic controllers or field data."}

    # ---------------------------------------------------------------- reports
    def comparison_rows(self) -> list[dict]:
        if not self.result:
            raise AdapterError("No completed training run yet.")
        r = self.result
        rows = []
        for k, m in r["methods"].items():
            rows.append({"method": m["label"], "federated": m["federated"], "mae": round(m["avg"]["mae"], 3), "rmse": round(m["avg"]["rmse"], 3),
                         "mape_pct": round(m["avg"]["mape"], 2), "rounds": m["rounds"], "bytes_up": m["bytes_up"], "bytes_total": m["bytes_total"],
                         "train_windows": m["dataset_windows"], "duration_s": m["duration_s"]})
        for k, label in (("historical_average", "Historical average (baseline)"), ("last_value", "Last value (baseline)")):
            b = r["baselines"][k]["avg"]
            rows.append({"method": label, "federated": False, "mae": round(b["mae"], 3), "rmse": round(b["rmse"], 3), "mape_pct": round(b["mape"], 2),
                         "rounds": 0, "bytes_up": 0, "bytes_total": 0, "train_windows": 0, "duration_s": 0})
        return rows

    def forecast_csv(self, method="fedavg") -> str:
        ds = self.ds
        model, p, mu, sd = self._model(method)
        rows = []
        for i, sid in enumerate(ds.sensor_ids):
            s, t = ds.windows(np.array([i]), ds.t_val, ds.T, 1)
            if not len(s):
                continue
            lags, y, tod, we = ds.batch(s, t, mu, sd)
            yh, _ = model.forward(p, model.featurize(lags, tod, we))
            yh = np.maximum(yh * sd + mu, 0); y = y * sd + mu
            for j, h in enumerate(HORIZONS):
                rows.append(pd.DataFrame({"forecast_made_at": [self._ts(int(a)) for a in t], "target_time": [self._ts(int(a + h - 1)) for a in t], "sensor_id": str(sid),
                                          "zone": self.zone_names[int(self.zones[i])], "horizon_min": h * ds.interval_min, "predicted_flow": np.round(yh[:, j], 2), "observed_flow": np.round(y[:, j], 2)}))
        return pd.concat(rows).to_csv(index=False)

    def report_md(self) -> str:
        r = self.result
        if not r:
            raise AdapterError("No completed training run yet.")
        m = r["meta"]
        lines = [f"# FedFlow report: {self.label}", "", f"**Data:** {m['data_label']}", f"Source: {self.source_name}  ", f"Sensors: {m['sensors']} · zones (clients): {m['zones']} · interval: {m['interval_min']} min · model: {m['model']} ({m['params']:,} parameters)",
                 f"Generated: {r['finished_at']}", "", "## Method comparison (held-out test period)", "", "| Method | MAE | RMSE | MAPE % | Rounds | Bytes exchanged | Duration s |", "|---|---|---|---|---|---|---|"]
        for x in self.comparison_rows():
            lines.append(f"| {x['method']} | {x['mae']} | {x['rmse']} | {x['mape_pct']} | {x['rounds']} | {x['bytes_total']:,} | {x['duration_s']} |")
        lines += ["", "## Notes", "- All metrics were computed by executing the models on windows never used for training or model selection.",
                  f"- Privacy: clip={m['privacy']['clip']}, noise={m['privacy']['noise']}, secure aggregation={m['privacy']['secure_agg']}. {m['privacy']['note']}"]
        if self.provenance in ("synthetic_demo", "synthetic_sample"):
            lines.append("- **The dataset is synthetic demonstration data. These results say nothing about real Mumbai traffic.**")
        lines.append("- Signal recommendations, where shown, are simulated and not field-validated.")
        return "\n".join(lines)


# =============================================================================== registry
_REG: dict[str, Workspace] = {}
_REG_LOCK = threading.Lock()


def get(city: str) -> Workspace:
    if city not in CITIES:
        raise AdapterError("Unknown workspace.")
    with _REG_LOCK:
        if city not in _REG:
            _REG[city] = Workspace(city)
        ws = _REG[city]
    if ws.kind == "benchmark":
        ws.load_benchmark()
    return ws
