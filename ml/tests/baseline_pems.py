"""Deterministic PeMS reference run. Usage: python baseline.py <ml_dir> <out.json>"""
import sys, os, json, hashlib, numpy as np
ml = sys.argv[1]; sys.path.insert(0, ml)
from fedflow.data import PeMS
from fedflow.models import MODELS
from fedflow.fl import *
d = PeMS(os.path.join(ml, "data/pems08.npz"), os.path.join(ml, "data/distance.csv"))
zones = d.zones(8)
out = {"zones_md5": hashlib.md5(zones.astype(np.int64).tobytes()).hexdigest(), "zone_sizes": np.bincount(zones).tolist(),
       "layout_md5": hashlib.md5(np.round(d.layout(),6).tobytes()).hexdigest()}
for mname, strat in (("mlp","fedavg"),("gru","fedprox")):
    cfg = FLConfig(model=mname, strategy=strat, rounds=3, local_steps=8, batch=64, seed=1, clip=5.0 if strat=="fedprox" else 0.0, noise=0.5 if strat=="fedprox" else 0.0, dropout=0.25)
    m = MODELS[mname]()
    gp, (mu, sd), clients, hist = run_federated(d, zones, m, cfg, log=None)
    test = evaluate(m, gp, d, np.arange(d.N), mu, sd, d.t_val, d.T, stride=12)
    out[f"{mname}_{strat}"] = {"val_mae": [h["val_mae"] for h in hist], "bytes": hist[-1]["bytes_up"], "test": test["avg"], "mu": mu, "sd": sd,
        "w_md5": hashlib.md5(flatten(gp).tobytes()).hexdigest()}
cfg = FLConfig(model="mlp", rounds=2, local_steps=8, seed=2)
m = MODELS["mlp"]()
p, (mu, sd) = run_centralised(d, zones, m, cfg)
out["central_w_md5"] = hashlib.md5(flatten(p).tobytes()).hexdigest()
loc = run_local_only(d, zones, m, cfg)
out["local_w_md5"] = hashlib.md5(flatten(loc[0][0]).tobytes()).hexdigest()
out["hist_avg"] = historical_average(d, np.arange(d.N))["avg"]
out["last_value"] = last_value(d, np.arange(d.N))["avg"]
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out)[:600])
