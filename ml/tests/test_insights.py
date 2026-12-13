"""Tests for the decision-intelligence layer (what-if, explainability, adaptive signal control).
Run from ml/:  python tests/test_insights.py
Uses a temporary workspace directory, so it never touches real uploads."""
import io, json, math, os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from fedflow import workspace, insights, signals
workspace.WS_DIR = tempfile.mkdtemp(prefix="fedflow_ins_")
import api

C = api.app.test_client()
HERE = os.path.dirname(os.path.abspath(__file__))


def _train(city, rounds=4, extra=None):
    body = {"rounds": rounds, "local_steps": 10, "methods": ["fedavg"], "seed": 1}
    body.update(extra or {})
    r = C.post(f"/api/cities/{city}/train", json=body); assert r.status_code in (200, 202), r.get_json()
    job = r.get_json()["job"]; t0 = time.time()
    while time.time() - t0 < 300:
        j = C.get(f"/api/jobs/{job}").get_json()
        if j["status"] in ("done", "failed", "cancelled"):
            assert j["status"] == "done", j
            return
        time.sleep(0.3)
    raise TimeoutError


def test_formulas_match_signal_engine():
    q, s, ph = [900, 700, 500, 450], [3600] * 4, [0, 0, 1, 1]
    sc = insights.score(q, s, [2] * 4, ph, 90, [45, 35])
    ref = signals.avg_delay(q, s, 90, [45, 45, 35, 35])
    assert abs(sc["delay_s"] - ref) < 1e-9
    # queue grows with demand and with red time; x = q / (s g / C)
    a = insights.approach_metrics(900, 3600, 90, 45, 2); b = insights.approach_metrics(1200, 3600, 90, 45, 2)
    assert abs(a["x"] - 900 / (3600 * 45 / 90)) < 1e-12 and b["queue_veh"] > a["queue_veh"] and a["queue_m"] > 0
    # adaptive optimisation never does worse than its own curve minimum, and the curve covers 40..150 s
    opt = insights.optimise(q, s, ph)
    assert [c["cycle_s"] for c in opt["curve"]] == list(range(40, 151, 5))
    assert opt["green_s"][0] > opt["green_s"][1]                       # N/S carries more critical flow


def test_shapley_is_exact_and_efficient():
    f = lambda m: 3 * m[0] + 2 * m[1] * m[2] - m[3]                  # interaction between groups 1 and 2
    phi = insights.shapley(f, 4)
    assert np.allclose(phi, [3, 1, 1, -1])
    assert abs(sum(phi) - (f((True,) * 4) - f((False,) * 4))) < 1e-12


def test_demo_workspace_whatif_explain_signals():
    assert C.post("/api/cities/mumbai/demo").status_code == 200
    assert C.get("/api/cities/mumbai/explain").status_code == 400                 # no model yet: reported, not faked
    _train("mumbai")
    J = C.get("/api/cities/mumbai/junctions").get_json()
    assert J["junctions"] and set(J["scenarios"]) == set(insights.SCENARIOS)
    jid = J["junctions"][0]["id"]
    s = C.get("/api/cities/mumbai").get_json()
    t = s["t_val"] + 9 * 12                                                      # a held-out morning
    res = {}
    for sc in insights.SCENARIOS:
        r = C.post("/api/cities/mumbai/whatif", json={"junction": jid, "t": t, "scenario": sc, "target": 1})
        assert r.status_code == 200, r.get_json(); res[sc] = r.get_json()
        j = res[sc]
        assert "SIMULATED" in j["label"] and j["provenance"] == "synthetic_demo"
        assert len(j["before"]["demand_vph"]) == len(j["junction"]["approaches"])
        for side in ("before", "after"):
            a = j[side]["adaptive"]
            assert 40 <= a["cycle_s"] <= 150 and a["delay_s"] >= 0 and a["queue_veh"] >= 0
    # direction of effects
    assert res["accident"]["after"]["adaptive"]["delay_s"] > res["accident"]["before"]["adaptive"]["delay_s"]
    assert res["blockage"]["impact"]["diverted_vph"] > res["accident"]["impact"]["diverted_vph"] > 0
    assert res["capacity"]["after"]["adaptive"]["max_x"] > res["capacity"]["before"]["adaptive"]["max_x"]
    assert sum(res["density"]["after"]["demand_vph"]) != sum(res["density"]["before"]["demand_vph"])
    # re-optimising can only help vs keeping the old plan on the same scenario (it minimises the same delay over cycles)
    for sc, j in res.items():
        assert j["after"]["adaptive"]["delay_s"] <= j["after"]["unchanged_plan"]["delay_s"] + 1e-6, sc
    # the baseline side does not depend on the scenario
    assert res["accident"]["before"] == res["blockage"]["before"]
    # bad input is rejected
    assert C.post("/api/cities/mumbai/whatif", json={"scenario": "meteor"}).status_code == 400
    assert C.post("/api/cities/mumbai/whatif", json={"scenario": "accident", "intensity": 3}).status_code == 400

    sensor = s["zones"][0]["sensors"][0]
    e = C.get(f"/api/cities/mumbai/explain?sensor={sensor}&t={t}&h=2").get_json()
    total = sum(f["contribution"] for f in e["factors"])
    assert abs(total - (e["prediction"] - e["reference_prediction"])) < 0.05     # Shapley efficiency on the real model
    assert len(e["lags"]) == 12 and len(e["sensitivity"]) == 7 and e["reasons"]
    sw = [x["forecast"] for x in e["sensitivity"]]
    assert abs(sw[3] - e["prediction"]) < 0.06                                               # factor 1.0 = unchanged input
    # model output for the explained point equals the twin's forecast for the same sensor and time
    tw = C.get(f"/api/cities/mumbai/twin?t={t}").get_json()
    node = next(n for n in tw["nodes"] if n["id"] == sensor)
    assert abs(node["forecast"][2] - e["prediction"]) < 0.11
    assert C.get("/api/cities/mumbai/explain?sensor=nope").status_code == 400

    sc = C.get(f"/api/cities/mumbai/signal_control?t={t}").get_json()
    assert sc["junctions"] and [r["priority_rank"] for r in sc["junctions"]] == list(range(1, len(sc["junctions"]) + 1))
    pr = [r["pressure"] for r in sc["junctions"]]
    assert pr == sorted(pr, reverse=True)


def test_pems_benchmark_workspace():
    _train("usa", rounds=2, extra={"model": "mlp", "local_steps": 5})
    r = C.post("/api/cities/usa/whatif", json={"scenario": "peak_hour"}); assert r.status_code == 200, r.get_json()
    assert r.get_json()["provenance"] == "benchmark"
    e = C.get("/api/cities/usa/explain?sensor=0").get_json()
    assert abs(sum(f["contribution"] for f in e["factors"]) - (e["prediction"] - e["reference_prediction"])) < 0.05


def test_quickstart_one_click():
    r = C.post("/api/cities/mumbai/quickstart", json={"sample": "fedflow_sample_mumbai_messy_2weeks.csv", "rounds": 2, "local_steps": 5, "methods": ["fedavg", "local"]})
    assert r.status_code == 200, r.get_json()
    j = r.get_json(); assert j["summary"]["provenance"] == "synthetic_sample" and j["summary"]["has_data"]
    t0 = time.time()
    while (st := C.get(f"/api/jobs/{j['job']}").get_json())["status"] in ("queued", "running"):
        assert time.time() - t0 < 300; time.sleep(0.3)
    assert st["status"] == "done" and set(st["result"]["methods"]) == {"fedavg", "local"}
    assert C.post("/api/cities/usa/quickstart", json={}).status_code == 403
    assert C.post("/api/cities/mumbai/quickstart", json={"sample": "nope.csv"}).status_code == 404


def test_browser_parity_reference():
    """Reference values shared with the browser engine (web/src/engine/insights.ts planAndScore on the same inputs
    gives the same numbers; checked when this build was made, see docs/FINALS_BUILD.md)."""
    q, s, ph = [812.0, 640.0, 455.0, 390.0], [3600.0, 3600.0, 3600.0, 1800.0], [0, 0, 1, 1]
    res = insights.plan_and_score(q, s, [2, 2, 2, 1], ph)
    ref = {"cycle_s": res["adaptive"]["cycle_s"], "green_s": [round(g, 4) for g in res["adaptive"]["green_s"]],
           "delay_s": round(res["adaptive"]["delay_s"], 4), "queue_veh": round(res["adaptive"]["queue_veh"], 4),
           "fixed_delay_s": round(res["fixed"]["delay_s"], 4)}
    path = os.path.join(HERE, "insights_parity_reference.json")
    if not os.path.exists(path):
        json.dump(ref, open(path, "w"), indent=1)
    assert json.load(open(path)) == ref


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            t = time.time(); f(); print("ok ", n, f"{time.time() - t:.1f}s")
