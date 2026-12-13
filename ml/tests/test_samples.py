"""Run every shipped sample CSV through the real backend path:
upload -> validate -> build -> zones -> federated training -> metrics -> twin -> signals -> reports,
plus model persistence across a simulated API restart and the demo pacing option.

Run from ml/:  python tests/test_samples.py      (~1-2 min)
Uses a temporary workspace directory, so it never touches real uploads."""
import io, os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fedflow import workspace
workspace.WS_DIR = tempfile.mkdtemp(prefix="fedflow_samples_")
import api

C = api.app.test_client()
SAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples")
FILES = ["fedflow_sample_mumbai_4weeks_5min.csv", "fedflow_sample_mumbai_messy_2weeks.csv", "fedflow_sample_wide_15min.csv"]


def wait(job, timeout=600):
    t = time.time(); since = 0; ev = []
    while time.time() - t < timeout:
        j = C.get(f"/api/jobs/{job}?since={since}").get_json()
        ev += j["events"]; since = j["next"]
        if j["status"] in ("done", "failed", "cancelled"):
            return j, ev
        time.sleep(0.3)
    raise TimeoutError


def run(name, rounds=6, pace=0):
    path = os.path.join(SAMPLES, name)
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}: run python samples/make_samples.py first")
    C.delete("/api/cities/mumbai/data")
    r = C.post("/api/cities/mumbai/upload", data={"file": (open(path, "rb"), name)}, content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    cfg = r.get_json()["suggested"]
    v = C.post("/api/cities/mumbai/validate", json={"config": cfg})
    assert v.status_code == 200, v.get_json()
    rep, q = v.get_json()["report"], v.get_json()["quality"]
    assert rep["ok"], rep["errors"]
    assert q["grid"]["cells"] == rep["steps"] * rep["sensors"]
    b = C.post("/api/cities/mumbai/build", json={"config": cfg}).get_json()
    assert b["has_data"] and len(b["zones"]) >= 2, b
    t = C.post("/api/cities/mumbai/train", json={"rounds": rounds, "local_steps": 15, "pace_ms": pace})
    assert t.status_code == 202, t.get_json()
    j, ev = wait(t.get_json()["job"])
    assert j["status"] == "done", j.get("error")
    res = j["result"]
    tw = C.get("/api/cities/mumbai/twin").get_json(); assert "nodes" in tw, tw
    sg = C.get("/api/cities/mumbai/signals?h=1").get_json(); assert "junctions" in sg, sg
    for what in ("report.md", "comparison.csv", "results.json", "forecasts.csv", "processed.csv"):
        assert C.get(f"/api/cities/mumbai/report/{what}").status_code == 200, what
    m = res["methods"]
    print(f"{name}: sensors={b['sensors']} zones={len(b['zones'])} ({b['zone_how']}) interval={b['interval_min']}min days={rep['days']} "
          f"warnings={len(rep['warnings'])} dropped={rep['sensors_dropped']} quality={q['score']['value']} anomalies={[a['day'] for a in q['anomalies']]}")
    print("   MAE  " + "  ".join(f"{k}={v['avg']['mae']:.2f}" for k, v in m.items()) +
          f"  hist.avg={res['baselines']['historical_average']['avg']['mae']:.2f}  junctions={len(sg['junctions'])} "
          f"mean delay change={sg['mean_delay_change_pct']}%  map={b['map']['kind']}")
    return res, ev, rep


def test_samples_and_persistence():
    outs = {}
    for f in FILES:
        outs[f] = run(f)
    # messy file: faults must be reported, not silently fixed
    rep = outs[FILES[1]][2]
    assert rep["duplicates"] > 0 and rep["negative"] > 0 and rep["non_numeric"] > 0 and rep["bad_timestamps"] > 0
    assert "EEH-SION-W" in rep["sensors_dropped"]
    assert any("constant" in w for w in rep["warnings"])

    # persistence: forget the in-memory workspace (= API restart) and check the models come back
    before = C.get("/api/cities/mumbai/results").get_json()["methods"]["fedavg"]["avg"]["mae"]
    tw_before = C.get("/api/cities/mumbai/twin?t=500").get_json()["nodes"][0]["forecast"]
    workspace._REG.clear()
    s = C.get("/api/cities/mumbai").get_json()
    assert s["trained"] == ["fedavg", "fedprox"] and s["last_run"]["restored"], s.get("last_run")
    assert C.get("/api/cities/mumbai/results").get_json()["methods"]["fedavg"]["avg"]["mae"] == before
    assert C.get("/api/cities/mumbai/twin?t=500").get_json()["nodes"][0]["forecast"] == tw_before
    # a zone change invalidates the saved models
    C.put("/api/cities/mumbai/zones", json={"k": 3})
    workspace._REG.clear()
    assert C.get("/api/cities/mumbai").get_json()["trained"] == []
    print("persistence: restored after restart, invalidated after zone change")

    # pacing changes wall-clock time only, not the numbers
    a, _, _ = run(FILES[2], rounds=3, pace=0)
    b, ev, _ = run(FILES[2], rounds=3, pace=250)
    assert a["methods"]["fedavg"]["avg"] == b["methods"]["fedavg"]["avg"]
    print("pacing: identical metrics with and without pace_ms")


if __name__ == "__main__":
    test_samples_and_persistence()
    print("OK")
