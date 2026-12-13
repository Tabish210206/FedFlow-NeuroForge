"""Signal timing recommendations from forecast demand: Webster's split + HCM 2000 control-delay model.

Port of the dashboard's Signal Planner (web/src/pages/SignalPlanner.tsx) so the same logic can run on
any city's forecasts. A two-phase signal is assumed: phase A = north/south approaches, phase B = east/west.
Everything here is SIMULATED decision logic. It has not been validated with traffic controllers or field data.
"""
from __future__ import annotations
import math

LOST = 10.0            # s lost time per cycle (2 phases x 5 s)
SAT_PER_LANE = 1800.0  # veh/h/lane
T_ANALYSIS = 0.25      # h (15-minute HCM analysis period)


def avg_delay(q: list[float], s: list[float], C: float, g: list[float]) -> float:
    """Flow-weighted average control delay per vehicle (s): HCM 2000 uniform + incremental delay."""
    tot = n = 0.0
    for qv, sv, gv in zip(q, s, g):
        lam = gv / C
        cap = sv * lam
        if cap <= 0:
            continue
        x = qv / cap
        d1 = 0.5 * C * (1 - lam) ** 2 / (1 - min(1.0, x) * lam)
        d2 = 900 * T_ANALYSIS * ((x - 1) + math.sqrt((x - 1) ** 2 + 8 * 0.5 * x / (cap * T_ANALYSIS)))
        tot += (d1 + d2) * qv
        n += qv
    return tot / n if n > 0 else 0.0


def phases(labels: list[str]) -> list[int]:
    """Phase index per approach: N/S -> 0, E/W -> 1; without labels the approaches alternate."""
    out = []
    for i, a in enumerate(labels):
        a = (a or "").strip().upper()[:1]
        out.append(0 if a in ("N", "S") else 1 if a in ("E", "W") else i % 2)
    return out


def webster(q, s, ph):
    y = [v / sv for v, sv in zip(q, s)]
    yA = max([yy for yy, p in zip(y, ph) if p == 0] or [0.0])
    yB = max([yy for yy, p in zip(y, ph) if p == 1] or [0.0])
    tot = yA + yB
    Y = min(0.92, tot)
    best = None
    for C in range(40, 151, 5):
        gA = (C - LOST) * (yA / tot) if tot > 0 else (C - LOST) / 2
        gB = C - LOST - gA
        g = [gA if p == 0 else gB for p in ph]
        d = avg_delay(q, s, C, g)
        if best is None or d < best["delay"]:
            best = {"cycle": C, "green": [gA, gB], "delay": d, "Y": Y}
    return best


def fixed_plan(q, s, ph, C=120):
    g = (C - LOST) / 2
    return {"cycle": C, "green": [g, g], "delay": avg_delay(q, s, C, [g] * len(q)), "Y": None}


def junction_plan(current_vph, predicted_vph, scored_vph, labels, lanes=2, scored_on="observed", fixed_cycle=120):
    """Plan on the forecast, then score the adaptive plan and a fixed plan on `scored_vph`."""
    ph = phases(labels)
    s = [lanes * SAT_PER_LANE] * len(labels)
    plan = webster(predicted_vph, s, ph)
    g_adapt = [plan["green"][p] for p in ph]
    adaptive = {**plan, "delay": avg_delay(scored_vph, s, plan["cycle"], g_adapt)}
    fixed = fixed_plan(scored_vph, s, ph, fixed_cycle)
    change = (adaptive["delay"] - fixed["delay"]) / fixed["delay"] * 100 if fixed["delay"] > 0 else 0.0
    return {
        "current_vph": [round(v) for v in current_vph], "predicted_vph": [round(v) for v in predicted_vph],
        "approaches": labels, "phase": ph, "saturation_vph": s,
        "adaptive": {"cycle_s": adaptive["cycle"], "green_s": [round(adaptive["green"][0], 1), round(adaptive["green"][1], 1)],
                     "delay_s": round(adaptive["delay"], 1), "critical_ratio": round(adaptive["Y"], 3)},
        "fixed": {"cycle_s": fixed["cycle"], "green_s": [round(fixed["green"][0], 1), round(fixed["green"][1], 1)], "delay_s": round(fixed["delay"], 1)},
        "delay_change_pct": round(change, 1), "scored_on": scored_on,
        "label": "SIMULATED: not validated with traffic controllers or field data",
    }
