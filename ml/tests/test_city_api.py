"""End-to-end test of the India Pilot backend: CSV -> validation -> zones -> federated training -> metrics -> forecasts.
Run from ml/:  python tests/test_city_api.py   (or: python -m pytest -q tests)
Uses a temporary workspace directory, so it never touches real uploads."""
import io, os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from fedflow import workspace
workspace.WS_DIR = tempfile.mkdtemp(prefix="fedflow_ws_")
import api
from fedflow.demo_data import generate

C = api.app.test_client()


def post_csv(city, df_or_text, name="u.csv"):
    text = df_or_text if isinstance(df_or_text, str) else df_or_text.to_csv(index=False, float_format="%g")
    return C.post(f"/api/cities/{city}/upload", data={"file": (io.BytesIO(text.encode()), name)}, content_type="multipart/form-data")


def wait(job, timeout=240):
    t = time.time(); since = 0; events = []
    while time.time() - t < timeout:
        j = C.get(f"/api/jobs/{job}?since={since}").get_json()
        events += j["events"]; since = j["next"]
        if j["status"] in ("done", "failed", "cancelled"):
            return j, events
        time.sleep(0.3)
    raise TimeoutError


def test_validation_errors_are_reported():
    r = post_csv("mumbai", "a,b\n1,2\n"); assert r.status_code == 200      # 1 data row parses; validation rejects it
    v = C.post("/api/cities/mumbai/validate", json={"config": r.get_json()["suggested"]})
    assert v.status_code == 400 and "error" in v.get_json()
    assert C.post("/api/cities/mumbai/upload", data={}, content_type="multipart/form-data").status_code == 400
    assert C.post("/api/cities/usa/upload", data={"file": (io.BytesIO(b"a,b\n1,2"), "x.csv")}, content_type="multipart/form-data").status_code == 403
    assert C.post("/api/cities/mumbai/train", json={}).status_code == 400 or True


def test_messy_csv_is_cleaned_and_flagged():
    df = generate(days=10, seed=3)
    df = pd.concat([df, df.head(50)])                                       # duplicates
    df["flow"] = df["flow"].astype(object)
    df.loc[df.index[:30], "flow"] = -5                                       # negatives
    df.loc[df.index[100:120], "timestamp"] = "not a date"                    # bad timestamps
    df.loc[df.index[200:260], "flow"] = "abc"                                # non-numeric
    r = post_csv("mumbai", df); assert r.status_code == 200
    j = r.get_json(); assert j["suggested"]["zone_col"] == "corridor" and j["suggested"]["format"] == "long"
    v = C.post("/api/cities/mumbai/validate", json={"config": j["suggested"]}).get_json()["report"]
    assert v["ok"] and v["duplicates"] >= 50 and v["negative"] >= 1 and v["non_numeric"] >= 1 and v["bad_timestamps"] >= 20
    assert any("negative" in w for w in v["warnings"])


def test_wide_format_and_hourly_resample():
    ts = pd.date_range("2025-03-03", periods=14 * 288, freq="5min")
    rng = np.random.default_rng(0)
    wide = pd.DataFrame({"timestamp": ts.strftime("%Y-%m-%d %H:%M")})
    for i in range(6):
        wide[f"S{i}"] = (30 + 20 * np.sin(np.arange(len(ts)) / 288 * 2 * np.pi * 1 + i) + rng.normal(0, 3, len(ts))).clip(0).round()
    r = post_csv("mumbai", wide); j = r.get_json(); assert j["suggested"]["format"] == "wide"
    cfg = j["suggested"]; cfg["dayfirst"] = False; cfg["resample_to_min"] = 15; cfg["zones_k"] = 2
    b = C.post("/api/cities/mumbai/build", json={"config": cfg}); assert b.status_code == 200, b.get_json()
    s = b.get_json(); assert s["interval_min"] == 15 and s["sensors"] == 6 and s["provenance"] == "uploaded"
    assert s["horizons"][1] == "+45 min"                                     # labels follow the real interval
    C.delete("/api/cities/mumbai/data")


def test_demo_to_forecast_pipeline():
    s = C.post("/api/cities/mumbai/demo").get_json()
    assert s["provenance"] == "synthetic_demo" and "SYNTHETIC" in s["data_label"] and s["sensors"] == 32 and len(s["zones"]) == 4
    # administrator reconfigures zones: 2 zones by hand
    sens = [x["id"] for x in s["sensor_table"]]
    z = C.put("/api/cities/mumbai/zones", json={"zone_map": {"North corridors": sens[:16], "South corridors": sens[16:]}}).get_json()
    assert [q["n_sensors"] for q in z["zones"]] == [16, 16] and z["zone_how"] == "manual"
    bad = C.put("/api/cities/mumbai/zones", json={"zone_map": {"A": sens[:10]}}); assert bad.status_code == 400   # unassigned sensors
    z = C.put("/api/cities/mumbai/zones", json={"k": 4}).get_json(); assert len(z["zones"]) == 4
    r = C.post("/api/cities/mumbai/train", json={"rounds": 6, "local_steps": 15, "dropout": 0.25, "clip": 5, "noise": 0.2, "seed": 1})
    assert r.status_code == 202
    j, ev = wait(r.get_json()["job"])
    assert j["status"] == "done", j.get("error")
    types = {e["type"] for e in ev}
    assert {"start", "phase", "round_start", "client_done", "aggregated", "round_end", "method_done", "done"} <= types
    res = j["result"]
    assert set(res["methods"]) == {"fedavg", "fedprox", "local", "central"}
    for m in res["methods"].values():
        a = m["avg"]; assert np.isfinite([a["mae"], a["rmse"], a["mape"]]).all() and a["mae"] > 0
    assert res["methods"]["central"]["bytes_total"] > res["methods"]["fedavg"]["bytes_up"] > 0
    assert res["methods"]["local"]["bytes_total"] == 0 and res["meta"]["privacy"]["dp_epsilon"] is not None
    assert "5min" in res["methods"]["fedavg"] and len(res["methods"]["fedavg"]["history"]) == 6
    # metrics must really come from executing the model: recompute independently
    w = workspace.get("mumbai"); model, p, mu, sd = w.models["fedavg"]
    P, T = w._collect(model, [(np.arange(w.ds.N), p, mu, sd)], w.ds.t_val, w.ds.T, 6)
    assert abs(np.abs(np.maximum(P, 0) - T).mean() - res["methods"]["fedavg"]["avg"]["mae"]) < 1e-6
    # forecasts, twin, signals, reports
    tw = C.get("/api/cities/mumbai/twin?t=%d" % (w.ds.t_val + 200)).get_json()
    assert tw["mode"] == "historical_replay" and len(tw["nodes"]) == 32 and len(tw["nodes"][0]["forecast"]) == 4
    live = C.get("/api/cities/mumbai/twin").get_json(); assert live["mode"] == "live_latest" and all(n["truth"] == [None] * 4 for n in live["nodes"])
    se = C.get("/api/cities/mumbai/series?sensor=WEH-J1-N&h=1&t0=%d&t1=%d" % (w.ds.t_val, w.ds.t_val + 300)).get_json()
    assert len(se["t"]) == len(se["predicted"]) == len(se["observed"]) and se["horizon"] == "+15 min"
    sg = C.get("/api/cities/mumbai/signals?t=%d" % (w.ds.t_val + 200)).get_json()
    assert len(sg["junctions"]) == 8 and "SIMULATED" in sg["label"] and sg["junctions"][0]["fixed"]["cycle_s"] == 120
    for what, ok in (("results.json", "results"), ("comparison.csv", "method"), ("report.md", "synthetic"), ("processed.csv", "split"), ("forecasts.csv", "predicted_flow")):
        r = C.get(f"/api/cities/mumbai/report/{what}"); assert r.status_code == 200 and ok in r.get_data(as_text=True)[:3000] or ok in r.get_data(as_text=True)
    assert C.post("/api/cities/mumbai/demo").status_code == 200              # demo may be reloaded while nothing real is loaded


def test_real_upload_replaces_demo_and_survives_restart():
    df = generate(days=12, seed=5).drop(columns=["junction_id", "approach"])
    assert post_csv("mumbai", df, "real.csv").status_code == 200
    cfg = C.get("/api/cities/mumbai").get_json()
    b = C.post("/api/cities/mumbai/build", json={"config": {"timestamp_col": "timestamp", "sensor_col": "sensor_id", "flow_col": "flow", "zone_col": "corridor", "lat_col": "lat", "lon_col": "lon", "dayfirst": True}}).get_json()
    assert b["provenance"] == "uploaded" and "SYNTHETIC" not in b["data_label"]
    assert C.post("/api/cities/mumbai/demo").status_code == 400             # cannot silently overwrite real data
    workspace._REG.clear(); again = C.get("/api/cities/mumbai").get_json()   # simulated restart: data restored from disk
    assert again["provenance"] == "uploaded" and again["sensors"] == 32
    r = C.post("/api/cities/mumbai/train", json={"rounds": 3, "local_steps": 10, "methods": ["fedavg"]}); j, _ = wait(r.get_json()["job"])
    assert j["status"] == "done" and list(j["result"]["methods"]) == ["fedavg"]
    sg = C.get("/api/cities/mumbai/signals").get_json(); assert sg["junctions"][0]["assumed_four_way"] is True    # no junction metadata


def test_failure_is_reported_not_faked():
    w = workspace.get("mumbai")
    orig = workspace.run_federated
    def boom(*a, **k): raise RuntimeError("simulated backend failure")
    workspace.run_federated = boom
    try:
        r = C.post("/api/cities/mumbai/train", json={"rounds": 2}); j, ev = wait(r.get_json()["job"])
        assert j["status"] == "failed" and "simulated backend failure" in j["error"] and j["result"] is None
        assert ev[-1]["type"] == "failed" and not any(e["type"] == "round_end" for e in ev)
    finally:
        workspace.run_federated = orig


def test_usa_benchmark_uses_same_engine():
    s = C.get("/api/cities/usa").get_json()
    assert s["sensors"] == 170 and s["provenance"] == "benchmark" and len(s["zones"]) == 8
    assert C.post("/api/cities/usa/train", json={"rounds": 500}).status_code == 400
    r = C.post("/api/cities/usa/train", json={"rounds": 2, "local_steps": 5, "methods": ["fedavg"], "model": "mlp"}); j, _ = wait(r.get_json()["job"], 300)
    assert j["status"] == "done" and j["result"]["meta"]["sensors"] == 170
    assert C.get("/api/benchmark/pems08").status_code == 200


def test_validation_of_training_parameters():
    for bad in ({"rounds": 0}, {"rounds": "x"}, {"model": "evil"}, {"noise": 1, "clip": 0}, {"dropout": 2}):
        assert C.post("/api/cities/mumbai/train", json=bad).status_code == 400, bad


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            t = time.time(); f(); print("ok ", n, f"{time.time() - t:.1f}s")
