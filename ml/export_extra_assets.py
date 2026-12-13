"""Exports measured speed and occupancy of the PeMS08 test window for the dashboard (web/public/data/test_speed_occ.json).

Same window as test_flow.json (written by run_experiments.py): t0 = t_val - 12 (one hour of context), to the end.
Speed (mph) and occupancy (0-1) are MEASURED by the loop detectors; nothing is modelled. Run from ml/:
    python export_extra_assets.py
"""
import base64, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "..", "web", "public", "data")
raw = np.load(os.path.join(HERE, "data", "pems08.npz"))["data"]          # (T, N, 3): flow, occupancy, speed
t0 = json.load(open(os.path.join(WEB, "test_flow.json")))["t0"]
occ = raw[t0:, :, 1].T                                                      # (N, steps)
spd = raw[t0:, :, 2].T


def b64_u16(a):
    return base64.b64encode(np.clip(np.round(a), 0, 65535).astype("<u2").tobytes()).decode()


out = {"t0": int(t0), "steps": int(occ.shape[1]), "sensors": int(occ.shape[0]),
       "speed_x10_u16": b64_u16(spd * 10), "occupancy_x10000_u16": b64_u16(occ * 10000),
       "units": {"speed": "mph (stored x10)", "occupancy": "fraction of time the detector is occupied (stored x10000)"},
       "source": "PeMS08 loop detectors, measured"}
json.dump(out, open(os.path.join(WEB, "test_speed_occ.json"), "w"))
print("wrote test_speed_occ.json", occ.shape, "speed mph range", float(spd.min()), float(spd.max()), "occ range", float(occ.min()), float(occ.max()))
