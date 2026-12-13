"""FedFlow city API (Flask). Connects CSV upload -> validation -> preprocessing -> zones -> federated
training -> forecasts -> signal recommendations -> reports, all on the NumPy engine in fedflow/.

Run:   python api.py                      (http://127.0.0.1:8001)
       FEDFLOW_CORS=http://localhost:5173 python api.py      (allow the Vite dev server)

This is the *Python backend* mode. The browser-only simulator in web/src/engine is a separate
JavaScript re-implementation; the India Pilot tab always says which one it is talking to.
Binds to 127.0.0.1 by default. No secrets are used. Uploads are parsed as CSV text only.
"""
from __future__ import annotations
import argparse
import fnmatch
import io
import json
import logging
import os

from flask import Flask, Response, jsonify, request, send_from_directory

from fedflow import adapter, insights, workspace
from fedflow.adapter import AdapterError, CityConfig

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIST = os.path.join(os.path.dirname(HERE), "web", "dist")
STATIC = os.path.join(HERE, "static")
log = logging.getLogger("fedflow.api")

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024          # 40 MB uploads
ALLOWED = [o.strip() for o in os.environ.get("FEDFLOW_CORS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]


@app.after_request
def cors(resp):
    origin = request.headers.get("Origin")
    if origin and ("*" in ALLOWED or origin in ALLOWED or any(fnmatch.fnmatch(origin, p) for p in ALLOWED if "*" in p)):
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Vary"] = "Origin"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Allow-Methods"] = "GET,POST,PUT,DELETE,OPTIONS"
        if request.headers.get("Access-Control-Request-Private-Network"):     # Chrome: public site (e.g. Netlify) -> local API
            resp.headers["Access-Control-Allow-Private-Network"] = "true"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


@app.errorhandler(AdapterError)
def _adapter_err(e):
    return jsonify({"error": str(e)}), 400


@app.errorhandler(413)
def _too_big(e):
    return jsonify({"error": "File is larger than 40 MB. Split it by period or aggregate it first."}), 413


@app.errorhandler(Exception)
def _any(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        return jsonify({"error": e.description}), e.code
    log.exception("unhandled error")
    return jsonify({"error": f"Server error: {type(e).__name__}: {e}"}), 500


def ws(city):
    return workspace.get(city)


def body():
    return request.get_json(silent=True) or {}


def _int(name, default=None):
    v = request.args.get(name)
    return default if v in (None, "") else int(v)


# ------------------------------------------------------------------ meta
@app.get("/api/health")
def health():
    return jsonify({"service": "FedFlow city API", "engine": "python-numpy", "version": "2.1",
                    "note": "Training here runs in Python (fedflow/fl.py). The browser simulator is a separate JavaScript implementation."})


@app.get("/api/cities")
def cities():
    out = []
    for c, m in workspace.CITIES.items():
        w = ws(c)
        out.append({"id": c, "label": m["label"], "kind": m["kind"], "provenance": w.provenance, "has_data": w.ds is not None,
                    "sensors": None if w.ds is None else w.ds.N, "trained": sorted(w.models)})
    return jsonify(out)


@app.get("/api/cities/<city>")
def summary(city):
    return jsonify(ws(city).summary())


# ------------------------------------------------------------------ data
@app.post("/api/cities/<city>/demo")
def demo(city):
    return jsonify(ws(city).load_demo(force=request.args.get("force") == "1"))


@app.post("/api/cities/<city>/upload")
def upload(city):
    w = ws(city)
    if w.kind == "benchmark":
        return jsonify({"error": "The USA benchmark is read-only."}), 403
    f = request.files.get("file")
    if f is None:
        raise AdapterError("Attach a CSV file in the 'file' field.")
    name = os.path.basename(f.filename or "upload.csv")[:120]
    df = adapter.read_csv(f.read())
    w.set_raw(df, name)
    cfg = adapter.guess_config(df)
    return jsonify({"source": name, "preview": adapter.preview(df), "suggested": cfg.__dict__})


@app.post("/api/cities/<city>/validate")
def validate(city):
    w = ws(city)
    cfg = CityConfig.from_dict(body().get("config", {}))
    prep = w.validate(cfg)
    rep = prep["report"]
    sens = prep["sensors"]
    q = workspace.Workspace.quality_of(prep) if len(prep["grid"]) else None
    return jsonify({"report": rep, "quality": q, "sensors": sens.head(200).astype(object).where(sens.head(200).notna(), None).to_dict("records")})


@app.get("/api/cities/<city>/quality")
def quality_view(city):
    w = ws(city)
    if w.ds is None or w.quality is None:
        return jsonify({"error": "No dataset is built yet."}), 404
    return jsonify(w.quality)


@app.post("/api/cities/<city>/build")
def build(city):
    w = ws(city)
    cfg = CityConfig.from_dict(body().get("config", {}))
    return jsonify(w.build(cfg, provenance="uploaded"))


@app.post("/api/cities/<city>/quickstart")
def quickstart(city):
    """One click for the demo: (optionally load a shipped sample) -> guess the column mapping -> validate and build
    -> start federated training with the default settings. Same functions as the step-by-step path; nothing is skipped."""
    w = ws(city)
    if w.kind == "benchmark":
        return jsonify({"error": "The USA benchmark is read-only."}), 403
    b = body()
    sample = b.get("sample")
    if sample:
        if sample not in {f["name"] for f in workspace.sample_files()}:
            return jsonify({"error": "unknown sample"}), 404
        w.set_raw(adapter.read_csv(open(os.path.join(workspace.SAMPLES_DIR, sample), "rb").read()), sample)
    if sample or w.ds is None:
        if w.raw is None:
            raise AdapterError("Upload a CSV (or pick a sample file) first.")
        w.build(adapter.guess_config(w.raw), provenance="uploaded")
    train = {k: b[k] for k in ("rounds", "local_steps", "pace_ms", "methods", "seed") if k in b}
    job = w.start_training(train)
    return jsonify({"job": job.id, "status": job.status, "summary": w.summary()})


@app.put("/api/cities/<city>/zones")
def zones(city):
    b = body()
    return jsonify(ws(city).set_zones(zone_map=b.get("zone_map"), k=b.get("k")))


@app.delete("/api/cities/<city>/data")
def clear(city):
    w = ws(city)
    if w.kind == "benchmark":
        return jsonify({"error": "The USA benchmark is read-only."}), 403
    w.clear()
    return jsonify(w.summary())


SAMPLE_INFO = {
    "fedflow_sample_mumbai_4weeks_5min.csv": "Recommended demo. 40 approach detectors at 10 junctions on 5 corridors, 28 days, 5-minute counts, coordinates. Includes a rain day and an incident.",
    "fedflow_sample_mumbai_messy_2weeks.csv": "Validation demo. Different column names plus duplicates, negatives, text values, bad timestamps, a dead and a stuck detector and an 8-hour outage.",
    "fedflow_sample_wide_15min.csv": "Wide format: one column per detector, 15-minute counts, no coordinates or zones (automatic clustering).",
}


@app.get("/api/samples")
def samples():
    return jsonify([{**f, "info": SAMPLE_INFO.get(f["name"], ""), "synthetic": True} for f in workspace.sample_files()])


@app.get("/api/samples/<name>")
def sample_download(name):
    if name not in {f["name"] for f in workspace.sample_files()}:
        return jsonify({"error": "unknown sample"}), 404
    return send_from_directory(workspace.SAMPLES_DIR, name, mimetype="text/csv", as_attachment=True)


@app.post("/api/cities/<city>/sample/<name>")
def sample_load(city, name):
    """Load a shipped sample through exactly the same path as an upload (read_csv -> guess -> preview)."""
    w = ws(city)
    if w.kind == "benchmark":
        return jsonify({"error": "The USA benchmark is read-only."}), 403
    if name not in {f["name"] for f in workspace.sample_files()}:
        return jsonify({"error": "unknown sample"}), 404
    df = adapter.read_csv(open(os.path.join(workspace.SAMPLES_DIR, name), "rb").read())
    w.set_raw(df, name)
    cfg = adapter.guess_config(df)
    return jsonify({"source": name, "preview": adapter.preview(df), "suggested": cfg.__dict__})


@app.get("/api/templates/<name>")
def template(name):
    from fedflow.demo_data import generate
    if name == "long":
        df = generate(days=1).iloc[:0]
        sample = generate(days=1)
        sample = sample[sample["sensor_id"].isin(["WEH-J1-N", "WEH-J1-S"])].head(8)
        csv = sample.drop(columns=["corridor", "lat", "lon", "junction_id", "approach"]).to_csv(index=False, float_format="%g")
    elif name == "long_full":
        sample = generate(days=1).head(8)
        csv = sample.to_csv(index=False, float_format="%g")
    elif name == "wide":
        csv = "timestamp,JUNCTION_A_N,JUNCTION_A_S,JUNCTION_B_N\n02/06/2025 00:00,12,14,9\n02/06/2025 00:05,11,15,10\n"
    else:
        return jsonify({"error": "unknown template"}), 404
    return Response(csv, mimetype="text/csv", headers={"Content-Disposition": f"attachment; filename=fedflow_template_{name}.csv"})


# ------------------------------------------------------------------ training
@app.post("/api/cities/<city>/train")
def train(city):
    job = ws(city).start_training(body())
    return jsonify({"job": job.id, "status": job.status}), 202


@app.get("/api/jobs/<job_id>")
def job(job_id):
    for c in workspace.CITIES:
        w = ws(c)
        if job_id in w.jobs:
            return jsonify(w.jobs[job_id].public(since=_int("since", 0)))
    return jsonify({"error": "unknown job"}), 404


@app.delete("/api/jobs/<job_id>")
def cancel(job_id):
    for c in workspace.CITIES:
        w = ws(c)
        if job_id in w.jobs:
            w.jobs[job_id].stop = True
            return jsonify({"ok": True})
    return jsonify({"error": "unknown job"}), 404


@app.get("/api/cities/<city>/results")
def results(city):
    w = ws(city)
    if not w.result:
        return jsonify({"error": "No completed training run yet."}), 404
    return jsonify(w.result)


# ------------------------------------------------------------------ forecasts, twin, signals
def _ready(city):
    w = ws(city)
    if w.ds is None:
        raise AdapterError("No dataset is built yet.")
    return w


@app.get("/api/cities/<city>/twin")
def twin(city):
    return jsonify(_ready(city).twin(_int("t"), request.args.get("method", "fedavg")))


@app.get("/api/cities/<city>/series")
def series(city):
    w = _ready(city)
    t0 = _int("t0", w.ds.t_val)
    t1 = _int("t1", min(w.ds.T, t0 + 3 * w.ds.steps_per_day))
    return jsonify(w.series(request.args.get("sensor", ""), t0, t1, _int("h", 1), request.args.get("method", "fedavg")))


@app.get("/api/cities/<city>/signals")
def sig(city):
    w = _ready(city)
    return jsonify(w.signals(_int("t"), _int("h", 1), float(request.args.get("lanes", 1)), _int("fixed_cycle", 120), request.args.get("method", "fedavg")))


# ------------------------------------------------------------------ decision intelligence (what-if, explainability, signal control)
@app.get("/api/cities/<city>/junctions")
def junction_list(city):
    w = _ready(city)
    return jsonify({"junctions": [{k: v for k, v in j.items()} | {"approaches": [{"label": a["label"], "sensor": a["sensor"]} for a in j["approaches"]]}
                                  for j in insights.junctions(w)], "scenarios": {k: {"label": v["label"], "kind": v["kind"], "default": v["default"], "what": v["what"]} for k, v in insights.SCENARIOS.items()}})


@app.post("/api/cities/<city>/whatif")
def whatif(city):
    b = body()
    return jsonify(insights.whatif(_ready(city), b.get("junction"), b.get("t"), b.get("scenario", "accident"), b.get("intensity"),
                                   int(b.get("target", 0)), int(b.get("h", 1)), b.get("method", "fedavg")))


@app.get("/api/cities/<city>/explain")
def explain(city):
    return jsonify(insights.explain(_ready(city), request.args.get("sensor"), _int("t"), _int("h", 2), request.args.get("method", "fedavg")))


@app.get("/api/cities/<city>/signal_control")
def signal_control(city):
    return jsonify(insights.signal_control(_ready(city), _int("t"), _int("h", 1), _int("fixed_cycle", 120), request.args.get("method", "fedavg")))


# ------------------------------------------------------------------ reports
def _download(text, name, mime):
    return Response(text, mimetype=mime, headers={"Content-Disposition": f"attachment; filename={name}"})


@app.get("/api/cities/<city>/report/<what>")
def report(city, what):
    w = _ready(city)
    if what == "results.json":
        if not w.result:
            raise AdapterError("No completed training run yet.")
        return _download(json.dumps({"summary": {k: v for k, v in w.summary().items() if k in ("city", "label", "provenance", "data_label", "source")}, "results": w.result}, indent=1), f"fedflow_{city}_results.json", "application/json")
    if what == "comparison.csv":
        import pandas as pd
        return _download(pd.DataFrame(w.comparison_rows()).to_csv(index=False), f"fedflow_{city}_comparison.csv", "text/csv")
    if what == "report.md":
        return _download(w.report_md(), f"fedflow_{city}_report.md", "text/markdown")
    if what == "processed.csv":
        if w.prep is None or w.kind == "benchmark":
            raise AdapterError("Processed export is available for uploaded or demo datasets.")
        return _download(adapter.processed_csv(w.ds, w.zones, w.zone_names, w.prep["report"]["start"]), f"fedflow_{city}_processed.csv", "text/csv")
    if what == "forecasts.csv":
        return _download(w.forecast_csv(), f"fedflow_{city}_test_forecasts.csv", "text/csv")
    return jsonify({"error": "unknown report"}), 404


@app.get("/api/benchmark/pems08")
def stored_benchmark():
    """The original PeMS08 benchmark outputs shipped with the repository (ml/results/results.json)."""
    p = os.path.join(HERE, "results", "results.json")
    return send_from_directory(os.path.dirname(p), "results.json", mimetype="application/json")


# ------------------------------------------------------------------ static UIs
@app.get("/ui/")
@app.get("/ui")
def ui():
    return send_from_directory(STATIC, "india_pilot.html")


@app.get("/")
def root():
    if os.path.exists(os.path.join(WEB_DIST, "index.html")):
        return send_from_directory(WEB_DIST, "index.html")
    return send_from_directory(STATIC, "india_pilot.html")


@app.get("/<path:p>")
def assets(p):
    if p.startswith("api/"):
        return jsonify({"error": "unknown endpoint"}), 404
    if os.path.exists(os.path.join(WEB_DIST, p)):
        return send_from_directory(WEB_DIST, p)
    return jsonify({"error": "not found"}), 404


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    app.run(host=a.host, port=a.port, threaded=True)
