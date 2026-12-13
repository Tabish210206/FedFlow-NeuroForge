"""Decision intelligence on top of the trained federated model: what-if scenarios, explanations and
adaptive signal control.

Nothing here trains or changes a model. Every number comes from (a) running the trained FedAvg model
(`Workspace.models[method]`) on real input windows, possibly modified by a scenario, and (b) published
traffic-engineering formulas (Webster 1958 green split, HCM 2000 control delay and back-of-queue).
Scenario effects (how much an accident cuts capacity, how much traffic diverts) are ASSUMPTIONS that are
returned with every result. All outputs are labelled SIMULATED: no field validation, no signal hardware.

The browser engine `web/src/engine/insights.ts` implements the same functions for the PeMS08 replay;
`tests/test_insights.py` checks both against fixed reference inputs.
"""
from __future__ import annotations
import math
from itertools import combinations

import numpy as np
import pandas as pd

from .adapter import AdapterError
from .models import HORIZONS, LAGS
from . import signals as sig

LOST = sig.LOST                 # 10 s lost time per cycle (two phases x (3 s amber + 2 s all-red))
SAT = sig.SAT_PER_LANE          # 1800 veh/h/lane
T_AN = sig.T_ANALYSIS           # 0.25 h
VEH_LEN_M = 7.0                 # queue storage per vehicle (m)
SEGMENT_M = 500.0               # approach length used for travel time
FREE_KMH = 40.0                 # urban free-flow speed for travel time
CO2_G_PER_VEH_S = 0.65          # idling CO2 per vehicle-second of delay (assumption, petrol car ~2.3 kg/l, 1 l/h idling)
MAX_DELAY_S = 1800.0            # report cap: beyond this the junction is gridlocked for the analysis period

SCENARIOS = {
    "peak_hour":  {"label": "Peak-hour surge", "kind": "demand", "default": 0.30,
                   "what": "Recent demand on every approach ramps up by the intensity (oldest lag +0, latest lag +intensity). The model then forecasts from these inputs."},
    "density":    {"label": "Increased vehicle density", "kind": "demand", "default": 0.25,
                   "what": "Every recent reading on every approach is multiplied by (1 + intensity)."},
    "directional": {"label": "Surge from one direction", "kind": "demand", "default": 0.50,
                    "what": "Recent readings of the target approach are multiplied by (1 + intensity)."},
    "accident":   {"label": "Accident at the junction", "kind": "capacity", "default": 0.50,
                   "what": "Target approach loses `intensity` of its saturation flow (0.5 = one of two lanes blocked); other approaches lose 5% (rubber-necking); 30% x intensity of the target demand diverts to neighbouring roads."},
    "blockage":   {"label": "Road blockage", "kind": "capacity", "default": 0.95,
                   "what": "Target approach loses `intensity` of its saturation flow; 70% x intensity of its demand diverts to neighbouring roads."},
    "capacity":   {"label": "Reduced capacity (roadworks / waterlogging)", "kind": "capacity", "default": 0.30,
                   "what": "Every approach loses `intensity` of its saturation flow (lane closures, waterlogging, slow traffic)."},
}
LABEL = "SIMULATED: trained FedAvg model + Webster/HCM 2000 formulas. Not field-validated; no signal hardware is controlled."


# ================================================================== traffic engineering (pure functions)
def approach_metrics(q: float, s: float, C: float, g: float, lanes: float) -> dict:
    """HCM 2000 control delay and back-of-queue for one approach. q, s in veh/h; C, g in s."""
    lam = g / C
    cap = s * lam
    if cap <= 0 or q <= 0:
        return {"x": 0.0, "delay_s": 0.0, "queue_veh": 0.0, "queue_m": 0.0, "capacity_vph": round(cap, 1)}
    x = q / cap
    d1 = 0.5 * C * (1 - lam) ** 2 / (1 - min(1.0, x) * lam)
    d2 = 900 * T_AN * ((x - 1) + math.sqrt((x - 1) ** 2 + 8 * 0.5 * x / (cap * T_AN)))
    d = min(d1 + d2, MAX_DELAY_S)
    q1 = q * (C - g) / 3600.0                                              # vehicles arriving during red
    q2 = 0.25 * cap * T_AN * ((x - 1) + math.sqrt((x - 1) ** 2 + 8 * 0.5 * x / (cap * T_AN)))   # overflow queue
    qv = q1 + max(q2, 0.0)
    return {"x": x, "delay_s": d, "queue_veh": qv, "queue_m": qv / max(lanes, 1.0) * VEH_LEN_M, "capacity_vph": cap}


def score(q, s, lanes, ph, C, green) -> dict:
    per = [approach_metrics(qv, sv, C, green[p], ln) for qv, sv, ln, p in zip(q, s, lanes, ph)]
    tot = sum(q)
    delay = sum(m["delay_s"] * qv for m, qv in zip(per, q)) / tot if tot > 0 else 0.0
    return {"cycle_s": C, "green_s": [round(green[0], 1), round(green[1], 1)], "delay_s": delay,
            "max_x": max(m["x"] for m in per), "queue_veh": sum(m["queue_veh"] for m in per), "approaches": per}


def optimise(q, s, ph, incumbent=None) -> dict:
    """Cycle 40..150 s (5 s steps) and green split (Webster's split as the start, then every 1 s split with 7 s minimum
    green) chosen to minimise HCM control delay on q. Returns the delay-vs-cycle curve (the 'why').
    `incumbent` = (cycle, [gA, gB]) of the running plan: it is kept when no candidate beats it."""
    y = [qv / sv if sv > 0 else 9.9 for qv, sv in zip(q, s)]
    yA = max([v for v, p in zip(y, ph) if p == 0] or [0.0])
    yB = max([v for v, p in zip(y, ph) if p == 1] or [0.0])
    tot = yA + yB
    curve, best = [], None
    for C in range(40, 151, 5):
        gw = (C - LOST) * (yA / tot) if tot > 0 else (C - LOST) / 2
        cands = [min(max(gw, 7.0), C - LOST - 7.0)] + [float(g) for g in range(7, int(C - LOST - 7) + 1)]
        bc = None
        for gA in cands:
            g = [gA, C - LOST - gA]
            d = sig.avg_delay(q, s, C, [g[p] for p in ph])
            if bc is None or d < bc[1] - 1e-12:
                bc = (C, d, g)
        curve.append({"cycle_s": C, "delay_s": round(min(bc[1], MAX_DELAY_S), 2)})
        if best is None or bc[1] < best[1] - 1e-12:
            best = bc
    kept = False
    if incumbent is not None:
        Ci, gi = incumbent
        di = sig.avg_delay(q, s, Ci, [gi[p] for p in ph])
        if di <= best[1]:
            best, kept = (Ci, di, list(gi)), True
    gw_best = (best[0] - LOST) * (yA / tot) if tot > 0 else (best[0] - LOST) / 2
    return {"cycle_s": best[0], "green_s": best[2], "y_phase": [yA, yB], "curve": curve, "webster_green_s": [gw_best, best[0] - LOST - gw_best], "kept_incumbent": kept}


def plan_and_score(q, s, lanes, ph, q_plan=None, fixed_cycle=120, incumbent=None) -> dict:
    """Adaptive plan on q_plan (forecast), scored on q; fixed plan scored on q."""
    opt = optimise(q_plan if q_plan is not None else q, s, ph, incumbent)
    adaptive = score(q, s, lanes, ph, opt["cycle_s"], opt["green_s"])
    g = (fixed_cycle - LOST) / 2
    fixed = score(q, s, lanes, ph, fixed_cycle, [g, g])
    return {"adaptive": adaptive, "fixed": fixed, "y_phase": opt["y_phase"], "curve": opt["curve"], "webster_green_s": opt["webster_green_s"], "kept_incumbent": opt["kept_incumbent"]}


def travel_time_s(delay_s: float) -> float:
    return SEGMENT_M / (FREE_KMH / 3.6) + delay_s


def shapley(f, n: int) -> list[float]:
    """Exact Shapley values for n feature groups. f(mask: tuple[bool]) -> value."""
    cache = {}
    def v(mask):
        if mask not in cache:
            cache[mask] = f(mask)
        return cache[mask]
    phi = [0.0] * n
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for k in range(n):
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for S in combinations(others, k):
                m0 = tuple(j in S for j in range(n))
                m1 = tuple(j in S or j == i for j in range(n))
                phi[i] += w * (v(m1) - v(m0))
    return phi


def _r(x, n=1):
    return None if x is None else round(float(x), n)


# ================================================================== model access on a workspace
class _Ctx:
    """Read-only view of a trained workspace: model, normalisation, horizons, units."""

    def __init__(self, ws, method: str = "fedavg"):
        if ws.ds is None:
            raise AdapterError("No dataset is built yet.")
        if method not in ws.models:
            raise AdapterError("Train a model first (the federated global model is used for insights).")
        self.ws, self.ds = ws, ws.ds
        self.model, self.p, self.mu, self.sd = ws.models[method]
        self.method = method
        self.to_vph = 60.0 / self.ds.interval_min
        self.p95 = np.nanpercentile(self.ds.flow[: self.ds.t_train], 95, axis=0)
        self.horizons_min = [h * self.ds.interval_min for h in HORIZONS]

    def lags(self, i: int, t: int) -> np.ndarray:
        raw = self.ds.flow[t - LAGS:t, i].astype(float)
        return np.where(np.isfinite(raw), raw, self.mu)

    def feats(self, t: int):
        tod, we = self.ds.time_feats(np.array([t - 1]))
        return float(tod[0]), float(we[0])

    def predict(self, lags: np.ndarray, tod: float, we: float) -> np.ndarray:
        """lags (12,) raw units -> (4,) raw units at the four horizons (clipped at 0, like the dashboard)."""
        x = self.model.featurize(((np.asarray(lags, float) - self.mu) / self.sd)[None, :], np.array([tod]), np.array([we]))
        y, _ = self.model.forward(self.p, x)
        return np.maximum(y[0] * self.sd + self.mu, 0)

    def clamp_t(self, t):
        return self.ws._clamp_t(t)

    def mae_at(self, j: int):
        r = self.ws.result or {}
        m = (r.get("methods") or {}).get(self.method) or {}
        v = m.get(f"{self.horizons_min[j]}min")
        return None if not isinstance(v, dict) else v.get("mae")


def junctions(ws) -> list[dict]:
    """Same grouping as Workspace.signals: junction_id metadata, else one detector = one four-way junction."""
    ds = ws.ds
    meta = ws.sensor_meta if ws.sensor_meta is not None and len(ws.sensor_meta) == ds.N else None
    groups: dict[str, list[int]] = {}
    for i in range(ds.N):
        j = None if meta is None or "junction" not in meta else meta.iloc[i]["junction"]
        groups.setdefault(str(j) if j is not None and not pd.isna(j) else f"single:{ds.sensor_ids[i]}", []).append(i)
    out = []
    for g, idx in groups.items():
        if len(idx) == 1:
            i = idx[0]
            appr = [{"label": l, "sensor": str(ds.sensor_ids[i]), "index": i, "share": 0.25} for l in "NSEW"]
            name, single = str(ds.sensor_ids[i]), True
        else:
            labels = [str(meta.iloc[i]["approach"]) if meta is not None and "approach" in meta and not pd.isna(meta.iloc[i]["approach"]) else "" for i in idx]
            appr = [{"label": (l or "NSEW"[k % 4])[:1].upper(), "sensor": str(ds.sensor_ids[i]), "index": i, "share": 1.0} for k, (i, l) in enumerate(zip(idx, labels))]
            name, single = g, False
        out.append({"id": name, "name": name, "zone": ws.zone_names[int(ws.zones[idx[0]])], "approaches": appr, "assumed_four_way": single})
    return out


def _find(ws, junction_id):
    js = junctions(ws)
    if not js:
        raise AdapterError("No junctions in this dataset.")
    if junction_id in (None, ""):
        return js[0]
    for j in js:
        if j["id"] == str(junction_id):
            return j
    raise AdapterError(f"Unknown junction '{junction_id}'.")


LANE_SIZING_VPH = 900.0         # lanes per approach: enough to serve its normal peak (p95) with about half the green


def _lanes(p95_interval: float, share: float, to_vph: float) -> int:
    return int(max(1, min(4, math.ceil(p95_interval * share * to_vph / LANE_SIZING_VPH))))


def _neighbours(ws, idx_in: set[int], k: int = 6) -> list[int]:
    ds = ws.ds
    pos = ds.layout()
    c = pos[list(idx_in)].mean(0)
    order = np.argsort(((pos - c) ** 2).sum(1))
    if ds.dist is not None:
        A = ds.adjacency()
        cand = [j for j in np.where(A[list(idx_in)].sum(0) > 0)[0] if j not in idx_in]
        if cand:
            cand = sorted(cand, key=lambda j: ((pos[j] - c) ** 2).sum())
            return [int(j) for j in cand[:k]]
    return [int(j) for j in order if j not in idx_in][:k]


# ================================================================== what-if
def whatif(ws, junction_id=None, t=None, scenario="accident", intensity=None, target=0, h_idx=1, method="fedavg") -> dict:
    if scenario not in SCENARIOS:
        raise AdapterError(f"Unknown scenario. Choose one of {', '.join(SCENARIOS)}.")
    sc = SCENARIOS[scenario]
    inten = float(sc["default"] if intensity is None else intensity)
    if not (0.0 <= inten <= 1.0):
        raise AdapterError("intensity must be between 0 and 1.")
    cx = _Ctx(ws, method)
    ds = cx.ds
    t = cx.clamp_t(t)
    h_idx = int(min(max(int(h_idx), 0), len(HORIZONS) - 1))
    j = _find(ws, junction_id)
    A = j["approaches"]
    target = int(min(max(int(target), 0), len(A) - 1))
    tod, we = cx.feats(t)
    ph = sig.phases([a["label"] for a in A])
    lanes = [_lanes(cx.p95[a["index"]], a["share"], cx.to_vph) for a in A]
    s_base = [ln * SAT for ln in lanes]

    def lags_for(k, a):
        L = cx.lags(a["index"], t)
        if scenario == "peak_hour":
            L = L * (1 + inten * np.linspace(0, 1, LAGS))
        elif scenario == "density":
            L = L * (1 + inten)
        elif scenario == "directional" and k == target:
            L = L * (1 + inten)
        return L

    base_pred = [cx.predict(cx.lags(a["index"], t), tod, we) for a in A]           # (4,) per approach, per interval
    scn_pred = [cx.predict(lags_for(k, a), tod, we) for k, a in enumerate(A)]
    q_base = [float(p[h_idx]) * a["share"] * cx.to_vph for p, a in zip(base_pred, A)]
    q_scn = [float(p[h_idx]) * a["share"] * cx.to_vph for p, a in zip(scn_pred, A)]
    s_scn = list(s_base)
    diverted = 0.0
    if scenario == "accident":
        s_scn = [sv * (1 - inten) if k == target else sv * 0.95 for k, sv in enumerate(s_scn)]
        diverted = q_scn[target] * 0.30 * inten
    elif scenario == "blockage":
        s_scn = [sv * max(1 - inten, 0.02) if k == target else sv for k, sv in enumerate(s_scn)]
        diverted = q_scn[target] * 0.70 * inten
    elif scenario == "capacity":
        s_scn = [sv * (1 - inten) for sv in s_scn]
    s_scn = [max(sv, 0.02 * SAT) for sv in s_scn]
    if diverted:
        q_scn[target] -= diverted

    before = plan_and_score(q_base, s_base, lanes, ph)
    keep = score(q_scn, s_scn, lanes, ph, before["adaptive"]["cycle_s"], before["adaptive"]["green_s"])   # old plan, no reaction
    after = plan_and_score(q_scn, s_scn, lanes, ph, incumbent=(before["adaptive"]["cycle_s"], before["adaptive"]["green_s"]))  # re-optimised

    # neighbour impact: diverted traffic (capacity scenarios) or half of the extra outflow (demand scenarios)
    idx_in = {a["index"] for a in A}
    nb = _neighbours(ws, idx_in)
    extra_vph = diverted if diverted else max(sum(q_scn) - sum(q_base), 0.0) * 0.5
    per_nb = extra_vph / cx.to_vph / max(len(nb), 1)                                # veh per interval each
    neigh = []
    for i in nb:
        f = cx.predict(cx.lags(i, t), tod, we)[h_idx]
        neigh.append({"sensor": str(ds.sensor_ids[i]), "zone": ws.zone_names[int(ws.zones[i])],
                      "before_ratio": _r(f / max(cx.p95[i], 1e-9), 3), "after_ratio": _r((f + per_nb) / max(cx.p95[i], 1e-9), 3),
                      "before_flow": _r(f), "after_flow": _r(f + per_nb)})

    def side(res, q, s, pred, label):
        a, fx = res["adaptive"], res["fixed"]
        return {"label": label, "demand_vph": [_r(v) for v in q], "saturation_vph": [_r(v) for v in s],
                "forecast_total": [_r(sum(p[k] * A[n]["share"] for n, p in enumerate(pred)) * cx.to_vph) for k in range(len(HORIZONS))],
                "adaptive": _pack(a, lanes), "fixed": _pack(fx, lanes),
                "congestion_pct": _r(min(a["max_x"], 2.0) * 100), "travel_time_s": _r(travel_time_s(a["delay_s"])),
                "y_phase": [_r(v, 3) for v in res["y_phase"]], "curve": res["curve"],
                "webster_green_s": [_r(v) for v in res["webster_green_s"]], "kept_incumbent": res["kept_incumbent"]}

    B = side(before, q_base, s_base, base_pred, "Current (forecast, no incident)")
    S = side(after, q_scn, s_scn, scn_pred, f"After: {sc['label']}")
    S["unchanged_plan"] = _pack(keep, lanes)
    improvement = (keep["delay_s"] - after["adaptive"]["delay_s"]) / keep["delay_s"] * 100 if keep["delay_s"] > 0 else 0.0
    vs_fixed = (after["fixed"]["delay_s"] - after["adaptive"]["delay_s"]) / after["fixed"]["delay_s"] * 100 if after["fixed"]["delay_s"] > 0 else 0.0
    veh_h = sum(q_scn) * 0.25                                                        # vehicles in the 15-min analysis period
    co2 = (keep["delay_s"] - after["adaptive"]["delay_s"]) * veh_h * CO2_G_PER_VEH_S / 1000.0
    return {
        "junction": {"id": j["id"], "zone": j["zone"], "approaches": [a["label"] for a in A], "sensors": [a["sensor"] for a in A],
                     "lanes": lanes, "assumed_four_way": j["assumed_four_way"]},
        "time": ws._ts(t), "t": int(t), "horizon": f"+{cx.horizons_min[h_idx]} min", "horizons": [f"+{m} min" for m in cx.horizons_min],
        "scenario": {"id": scenario, "label": sc["label"], "intensity": inten, "target": A[target]["label"], "what": sc["what"], "kind": sc["kind"]},
        "before": B, "after": S,
        "impact": {"delay_change_pct": _r((after["adaptive"]["delay_s"] - before["adaptive"]["delay_s"]) / max(before["adaptive"]["delay_s"], 1e-9) * 100),
                   "queue_change_veh": _r(after["adaptive"]["queue_veh"] - before["adaptive"]["queue_veh"]),
                   "replan_saving_pct": _r(improvement), "adaptive_vs_fixed_pct": _r(vs_fixed),
                   "co2_saved_kg_15min": _r(co2, 2), "diverted_vph": _r(diverted)},
        "neighbours": neigh,
        "assumptions": {"saturation_vph_per_lane": SAT, "lost_time_s": LOST, "queue_storage_m_per_veh": VEH_LEN_M, "segment_m": SEGMENT_M,
                        "free_flow_kmh": FREE_KMH, "co2_g_per_vehicle_second_idle": CO2_G_PER_VEH_S, "analysis_period_h": T_AN,
                        "demand": "forecast of the trained FedAvg model at the chosen horizon", "scenario": sc["what"],
                        "neighbours": "diverted (or half of the extra) traffic is spread evenly over the nearest connected sensors"},
        "label": LABEL, "provenance": ws.provenance, "method": method,
    }


def _pack(sc: dict, lanes) -> dict:
    return {"cycle_s": sc["cycle_s"], "green_s": sc["green_s"], "delay_s": _r(sc["delay_s"]), "max_x": _r(sc["max_x"], 3),
            "queue_veh": _r(sc["queue_veh"]), "oversaturated": sc["max_x"] > 1.0,
            "approaches": [{"x": _r(m["x"], 3), "delay_s": _r(m["delay_s"]), "queue_veh": _r(m["queue_veh"]), "queue_m": _r(m["queue_m"]),
                            "capacity_vph": _r(m["capacity_vph"])} for m in sc["approaches"]]}


# ================================================================== explainability
GROUPS = ["Last 15 min of flow", "Flow 15-60 min ago", "Time of day", "Weekday / weekend"]


def explain(ws, sensor=None, t=None, h_idx=2, method="fedavg") -> dict:
    cx = _Ctx(ws, method)
    ds = cx.ds
    t = cx.clamp_t(t)
    h_idx = int(min(max(int(h_idx), 0), len(HORIZONS) - 1))
    ids = [str(x) for x in ds.sensor_ids]
    i = 0 if sensor in (None, "") else (ids.index(str(sensor)) if str(sensor) in ids else None)
    if i is None:
        raise AdapterError("Unknown sensor.")
    L = cx.lags(i, t)
    tod, we = cx.feats(t)
    recent_n = max(1, round(15 / ds.interval_min)) if ds.interval_min <= 15 else 1
    ref = {"lags": np.full(LAGS, cx.mu), "tod": 0.5, "we": 0.0}

    def f(mask):
        lg = ref["lags"].copy()
        if mask[0]: lg[LAGS - recent_n:] = L[LAGS - recent_n:]
        if mask[1]: lg[:LAGS - recent_n] = L[:LAGS - recent_n]
        return float(cx.predict(lg, tod if mask[2] else ref["tod"], we if mask[3] else ref["we"])[h_idx])

    phi = shapley(f, 4)
    base_v = f((False,) * 4)
    pred = cx.predict(L, tod, we)
    y = float(pred[h_idx])
    sal = []
    for k in range(LAGS):
        L2 = L.copy(); L2[k] += 1.0
        g = float(cx.predict(L2, tod, we)[h_idx]) - y
        sal.append({"lag_min": -(LAGS - k) * ds.interval_min, "flow": _r(L[k]), "gradient": _r(g, 4), "attribution": _r(g * (L[k] - cx.mu), 2)})
    sweep = []
    for fct in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3):
        L3 = L.copy(); L3[LAGS - recent_n:] *= fct
        sweep.append({"factor": fct, "forecast": _r(cx.predict(L3, tod, we)[h_idx])})
    p95 = float(cx.p95[i])
    now = float(np.mean(L[LAGS - recent_n:]))
    prev = float(np.mean(L[LAGS - 2 * recent_n:LAGS - recent_n])) if LAGS >= 2 * recent_n else now
    trend = (now - prev) / max(prev, 1e-9) * 100
    ratio = y / max(p95, 1e-9)
    mae = cx.mae_at(h_idx)
    hour = tod * 24
    return _explain_payload(
        sensor=ids[i], zone=ws.zone_names[int(ws.zones[i])], time=ws._ts(t), t=int(t), horizon_min=cx.horizons_min[h_idx],
        horizons=[f"+{m} min" for m in cx.horizons_min], pred=[float(v) for v in pred], y=y, base_v=base_v, phi=phi, sal=sal, sweep=sweep,
        p95=p95, now=now, trend=trend, ratio=ratio, mae=mae, hour=hour, weekend=bool(we), unit=f"veh / {ds.interval_min} min",
        provenance=ws.provenance, method=method)


def _band(r):
    return "Free flow" if r < 0.55 else "Moderate" if r < 0.8 else "Busy" if r < 0.95 else "Heavy" if r < 1.05 else "Severe"


def _explain_payload(*, sensor, zone, time, t, horizon_min, horizons, pred, y, base_v, phi, sal, sweep, p95, now, trend, ratio, mae, hour, weekend, unit, provenance, method):
    order = sorted(range(4), key=lambda k: -abs(phi[k]))
    hh = int(hour) % 24
    peak = 7 <= hour < 11 or 17 <= hour < 21
    reasons = [
        f"Predicted flow in {horizon_min} min: {y:.0f} {unit}, {ratio * 100:.0f}% of this sensor's normal peak ({_band(ratio)}).",
        f"Current level: {now:.0f} {unit} ({now / max(p95, 1e-9) * 100:.0f}% of normal peak), {'rising' if trend > 3 else 'falling' if trend < -3 else 'steady'} "
        f"({trend:+.0f}% vs the 15 minutes before).",
        f"Time of day {hh:02d}:{int(round((hour - int(hour)) * 60)) % 60:02d} is {'a usual peak period' if peak else 'outside the usual peaks'}; "
        f"{'weekend' if weekend else 'weekday'} pattern.",
        f"Strongest driver: {GROUPS[order[0]].lower()} ({phi[order[0]]:+.1f} {unit} vs the model's reference forecast of {base_v:.0f}).",
    ]
    if mae is not None:
        reasons.append(f"Typical error of this model at +{horizon_min} min on held-out days: +/-{mae:.1f} {unit} (MAE).")
    return {"sensor": sensor, "zone": zone, "time": time, "t": t, "horizon": f"+{horizon_min} min", "horizons": horizons, "unit": unit,
            "forecast": [_r(v) for v in pred], "prediction": _r(y, 2), "reference_prediction": _r(base_v, 2), "normal_peak": _r(p95),
            "ratio": _r(ratio, 3), "band": _band(ratio), "now": _r(now), "trend_pct": _r(trend), "mae": _r(mae, 2),
            "factors": [{"name": GROUPS[k], "contribution": _r(phi[k], 2)} for k in range(4)],
            "lags": sal, "sensitivity": sweep, "reasons": reasons,
            "method_note": "Exact Shapley values over four input groups against a fixed reference input (all lags at the training mean, 12:00, weekday); "
                           "contributions add up to prediction minus reference. Lag attribution = finite-difference gradient x (lag - mean).",
            "label": "Explanation of the trained FedAvg model's own computation. It explains the model, not the cause of traffic.",
            "provenance": provenance, "method": method}


# ================================================================== adaptive signal control (all junctions)
def signal_control(ws, t=None, h_idx=1, fixed_cycle=120, method="fedavg") -> dict:
    cx = _Ctx(ws, method)
    t = cx.clamp_t(t)
    h_idx = int(min(max(int(h_idx), 0), len(HORIZONS) - 1))
    tod, we = cx.feats(t)
    rows = []
    for j in junctions(ws):
        A = j["approaches"]
        ph = sig.phases([a["label"] for a in A])
        lanes = [_lanes(cx.p95[a["index"]], a["share"], cx.to_vph) for a in A]
        s = [ln * SAT for ln in lanes]
        now = [float(np.mean(cx.lags(a["index"], t)[-3:])) * a["share"] * cx.to_vph for a in A]
        fc = [float(cx.predict(cx.lags(a["index"], t), tod, we)[h_idx]) * a["share"] * cx.to_vph for a in A]
        res = plan_and_score(fc, s, lanes, ph, fixed_cycle=fixed_cycle)
        a, fx = res["adaptive"], res["fixed"]
        x_ph = [max([m["x"] for m, p in zip(a["approaches"], ph) if p == q] or [0.0]) for q in (0, 1)]
        nxt = 0 if x_ph[0] >= x_ph[1] else 1
        rows.append({"id": j["id"], "zone": j["zone"], "approaches": [x["label"] for x in A], "lanes": lanes, "now_vph": [_r(v) for v in now],
                     "forecast_vph": [_r(v) for v in fc], "adaptive": _pack(a, lanes), "fixed": _pack(fx, lanes),
                     "delay_saving_pct": _r((fx["delay_s"] - a["delay_s"]) / fx["delay_s"] * 100 if fx["delay_s"] > 0 else 0.0),
                     "priority_phase": "N/S" if nxt == 0 else "E/W", "pressure": _r(max(x_ph), 3),
                     "assumed_four_way": j["assumed_four_way"]})
    rows.sort(key=lambda r: -(r["pressure"] or 0))
    for k, r in enumerate(rows):
        r["priority_rank"] = k + 1
    return {"t": int(t), "time": ws._ts(t), "horizon": f"+{cx.horizons_min[h_idx]} min", "junctions": rows,
            "mean_saving_pct": _r(np.mean([r["delay_saving_pct"] for r in rows]) if rows else 0.0),
            "label": LABEL, "provenance": ws.provenance, "method": method}
