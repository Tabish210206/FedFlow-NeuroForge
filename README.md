# FedFlow

**Traffic intelligence, learned privately.** FedFlow lets several traffic agencies (municipal corporation, highway authority, toll operators, police) train one shared traffic-flow forecasting model **without sharing their raw sensor data**. Each zone trains locally and sends only a protected model update; the coordinator combines them with secure aggregation, so it never sees a single zone's update.

Built for **AIORI Hackathon 3 · PS-003 (Federated Traffic-Flow Prediction with Communication-Cost Evaluation)** by Team NeuroForge.


> **Grand Finals build.** New: smart-traffic command centre with an animated digital twin, what-if scenario simulator, AI explainability and adaptive signal intelligence, all on the existing federated engine (browser for PeMS08, Python API for India Pilot). Details, new API endpoints, formulas and test results: [docs/FINALS_BUILD.md](docs/FINALS_BUILD.md). Netlify: `netlify.toml` is ready (see the presenter guide).

![Command centre](docs/screenshots/command.png)

## Highlights

| | |
|---|---|
| Accuracy | Federated GRU: **17.99 MAE** (veh / 5 min) on 12 unseen days, **18% better** than historical average, equal to centralised training on pooled data (18.22) |
| Communication | **14.7 KB** per zone per round; 4.7 MB for all of training vs 25.3 MB of raw data (**5.4× less**) |
| Heterogeneity | Non-IID road zones 17.98 ± 0.08 vs IID 18.01 ± 0.07 (3 seeds) |
| Scarce data | With 3 days of history per zone: **−8.7%** error vs training alone (up to −19% in one zone) |
| Cold start | A zone with no data gets a day-one model as good as its own model after 7 days |
| Robustness | 60% of zones offline each round: MAE 17.99 → 18.19 |
| Privacy | Pairwise-mask secure aggregation (Diffie–Hellman), update clipping, Gaussian DP with a Rényi-DP accountant |

## Architecture

```mermaid
flowchart LR
  subgraph Zone["Zone server (one per agency) - private"]
    S[(Sensors)] --> D[(Local data)] --> T[Local training: GRU]
  end
  T -- "clip + noise + mask, 14.7 KB" --> A[Secure aggregator: FedAvg / FedProx]
  A --> R[(Model registry)]
  R -- global model --> T
  R --> W[FedFlow dashboard]
```

One round: broadcast global model → each zone trains a few mini-batches on its own data → the update is clipped, optionally noised and masked → the coordinator sums the masked updates (masks cancel) → new global model.

## Repository layout

```
ml/                       Python: data, models, federated learning, experiments
  fedflow/data.py         CityDataset (any city) + PeMS08 loader, road graph, zones, sample windows
  fedflow/adapter.py      CSV upload: mapping, validation, resampling, gaps, splits, zones
  fedflow/workspace.py    India Pilot workspaces, training jobs, model persistence, forecasts, twin, signals, reports
  fedflow/quality.py      data-quality profile for the validation dashboard
  fedflow/signals.py      Webster + HCM signal recommendations
  fedflow/demo_data.py    SYNTHETIC demo generator (always labelled)
  api.py                  Flask API for the India Pilot (and the UI at /ui)
  static/india_pilot.html stand-alone India Pilot UI served by the API at /ui (no build step)
  samples/                synthetic sample CSVs + make_samples.py
  tests/                  test_core, test_city_api, test_samples, baseline_pems (PeMS regression)
  fedflow/models.py       TemporalMLP and GRU in NumPy (forward + backward), Adam, Huber loss
  fedflow/fl.py           clients, FedAvg / FedProx, secure aggregation, DP + accountant, baselines
  run_experiments.py      all benchmarks; writes ml/results/ and the web app's data files
  run_scenarios.py        scarce data, cold start, DP with many clients
  run_iid.py              IID vs non-IID partitions over 3 seeds
  server.py, client.py    networked federated learning over HTTP (multi-laptop)
  demo_network.sh         coordinator + 3 zone clients on one machine
  tests/test_core.py      gradient checks, secure-aggregation and accountant tests
  data/                   PeMS08 (pems08.npz, distance.csv)
web/                      React + TypeScript dashboard (Vite, Tailwind, Recharts)
  src/engine/             data decoding, models, in-browser federated simulator, forecasting
  src/pages/              Command Centre, Federated Studio, Forecasts, Signal Planner,
                          Privacy & Security, Benchmarks, Architecture, India Pilot
  src/pilot/              India Pilot views (React): data, zones, live training, comparison, twin, signals
docs/INDIA_PILOT.md       India Pilot: dataset format, API, honesty rules, implemented vs pending
docs/screenshots/         screenshots of the app
```

## Quick start

### Dashboard

Requires Node.js 20+.

```bash
cd web
npm install
npm run dev          # http://localhost:5173
npm run build        # static site in web/dist, deployable to any static host
```

### Experiments

Requires Python 3.10+.

```bash
cd ml
pip install -r requirements.txt
python tests/test_core.py          # correctness checks (a few seconds)
python run_experiments.py --quick  # smoke test, ~1 min
python run_experiments.py          # full benchmarks, ~10 min on a laptop CPU
python run_scenarios.py            # scarce data / cold start / DP at scale
python run_iid.py                  # IID vs non-IID, 3 seeds
```

`run_experiments.py` also exports the files in `web/public/data/` that the dashboard loads.

### Networked federated learning

On one machine:

```bash
cd ml && ./demo_network.sh
```

Across machines on the same network:

```bash
# coordinator
python server.py --clients 2 --rounds 10 --port 8000
# each zone machine
python client.py --server http://<coordinator-ip>:8000 --zone 0
python client.py --server http://<coordinator-ip>:8000 --zone 1
```

The coordinator only receives masked updates. Each client prints its true update size next to what it sent, and its final test error.

## India Pilot (Python backend + city workspace)

![India Pilot: live federated training](docs/screenshots/india_training.png)

A second workspace for city data, next to the PeMS08 benchmark. The complete Mumbai workflow runs on the real Python engine:

**CSV upload → validation → preprocessing → sensor mapping → zone creation → per-client datasets → federated training → secure aggregation → forecasting → dashboards** (model comparison, digital twin, signal engine, reports).

Full details (dataset format, API, honesty rules, implemented vs pending): [docs/INDIA_PILOT.md](docs/INDIA_PILOT.md).

### Exact setup and start commands

Requires Python 3.10+ and Node.js 20+.

```bash
# 1. Backend (terminal 1)
cd ml
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_core.py              # original correctness tests (seconds)
python tests/test_city_api.py          # India Pilot end-to-end tests (~30 s)
python tests/test_samples.py           # the three sample CSVs end to end (~1 min)
python tests/test_insights.py          # what-if, explainability, signal control (~10 s)
python api.py                          # API on http://127.0.0.1:8001

# 2. Frontend (terminal 2)
cd web
npm install
npm run dev                            # http://localhost:5173 → "India Pilot" tab (Vite forwards /api to :8001)

# or a production build, served by the API itself:
npm run build                          # writes web/dist
#   then open http://127.0.0.1:8001    (api.py serves web/dist at /)
```

The API binds to 127.0.0.1 and has no authentication; do not expose it publicly. Configuration: `ml/.env.example` (`FEDFLOW_CORS`) and `web/.env.example` (`VITE_API_BASE`, only needed when the app is hosted away from the API). No secrets are used.

### 5-minute demo script

1. Open the **India Pilot** tab. In *Data & validation*, press **Use this file** on `fedflow_sample_mumbai_4weeks_5min.csv` (or download it and drag it into the upload box).
2. Press **Validate**: quality score, completeness heatmap (sensor × day), weekly rhythm heatmap, weekday/weekend profiles, value distribution, anomalous days (the rain day is found), coverage. Then **Build workspace**.
3. *Zones & clients*: the north-up corridor map; each corridor is one federated client.
4. *Federated training*: keep **Demo pacing** on and press **Start**. Watch the five stages, the topology, per-round validation error, loss, uplink bytes and the round-by-client timeline update live.
5. *Model comparison*, *Digital twin* (opens on a weekday 09:00 in the held-out test period; press **Replay**), *Signal engine* (animated signal heads running the recommended cycles), *Reports*.
6. To show validation catching real-world faults, use `fedflow_sample_mumbai_messy_2weeks.csv`: duplicates, negatives, text values, bad timestamps, a dead detector (dropped) and a stuck detector (flagged) are all reported.

### Sample CSVs (`ml/samples/`, synthetic)

| File | What it shows |
|---|---|
| `fedflow_sample_mumbai_4weeks_5min.csv` | Recommended demo. 40 approach detectors at 10 junctions on 5 corridors, 28 days, 5-min counts, coordinates, one rain day and one incident. 24.9 MB |
| `fedflow_sample_mumbai_messy_2weeks.csv` | Validation demo: different column names plus injected faults. 7.7 MB |
| `fedflow_sample_wide_15min.csv` | Wide format, 15-min counts, no coordinates or zones (automatic clustering). 0.2 MB |

They are **synthetic**, generated by `python samples/make_samples.py`. Corridor names are notional and positions approximate. When loaded they are labelled *SYNTHETIC SAMPLE FILE* in every view, report and export. Say so in any presentation.

### Two environments

- **Browser simulator**: Command Centre, Federated Studio, Forecasts, Signal Planner, Privacy, Benchmarks, Architecture. A JavaScript re-implementation running on PeMS08 in the browser, works offline.
- **Python backend**: the India Pilot tab (Mumbai workspace and a USA/PeMS08 workspace). Real NumPy training through `ml/api.py`. If the API is down the tab says so and shows the start command; it never falls back to the simulator.

The stand-alone UI at <http://127.0.0.1:8001/ui> is a no-build fallback of the same workflow.

| Validation dashboard | Zones & sensor map | Digital twin |
|---|---|---|
| ![](docs/screenshots/india_validation.png) | ![](docs/screenshots/india_zones.png) | ![](docs/screenshots/india_twin.png) |
| **Model comparison** | **Signal engine** | **Command Centre (PeMS08)** |
| ![](docs/screenshots/india_compare.png) | ![](docs/screenshots/india_signals.png) | ![](docs/screenshots/command.png) |

### Tested and not tested

Tested in this version: all Python tests (core 4/4, city API 8/8, samples), PeMS08 regression **bit-identical** to the original code, `run_experiments.py --quick`, networked server + 2 clients, `npm run build`, and the full Mumbai flow in headless Chromium. **Not tested:** Safari/Firefox/mobile layouts, `npm run dev` proxy, the full-length experiment scripts, `demo_network.sh` with 3 clients, browser file-picker upload of the 25 MB sample, and any real Indian traffic data. Details: [docs/INDIA_PILOT.md](docs/INDIA_PILOT.md#not-tested--limits-read-before-the-demo).

## Using your own data

City CSVs: use the India Pilot (above). The older `.npz` route below still works for the PeMS-style benchmark.

`PeMS(npz_path, dist_path)` in `ml/fedflow/data.py` expects:

- an `.npz` file with key `data` of shape `(T, N, F)`: `T` time steps at 5-minute resolution, `N` sensors, feature 0 = flow (vehicles per 5 min);
- a CSV with columns `from,to,cost` giving road distances between sensor indices.

City controller counts (ATCS / ITMS) or camera counts converted to this format work without code changes. `PeMS` keeps the original constants (`TRAIN_DAYS`, `VAL_DAYS`, `FIRST_WEEKDAY`); for other layouts use `CityDataset` in `data.py` or the CSV adapter, and the number of zones in `PeMS.zones(k)`.

Main training settings live in `FLConfig` (`ml/fedflow/fl.py`): model (`mlp` / `gru`), strategy (`fedavg` / `fedprox`), rounds, local steps, batch size, learning rate, FedProx μ, clipping norm, DP noise, client dropout and secure aggregation.

## Results

| Method (MAE, veh / 5 min) | Raw data private | 15 min | 30 min | 60 min | Average |
|---|---|---|---|---|---|
| **FedAvg · GRU** | yes | 16.2 | 18.5 | 23.2 | **17.99** |
| FedAvg · TemporalMLP | yes | 16.0 | 18.2 | 23.0 | 17.79 |
| Centralised · GRU | no | 16.5 | 18.9 | 22.8 | 18.22 |
| Local-only · GRU | yes | 16.5 | 18.5 | 22.8 | 18.02 |
| Historical average | yes | 22.1 | 22.0 | 22.0 | 21.99 |
| Last value | yes | 19.5 | 24.0 | 34.5 | 23.50 |

Full numbers, per-zone results, privacy sweep and communication logs: `ml/results/results.json`.

## Data

**PeMS08**: Caltrans Performance Measurement System, District 8 (San Bernardino, California). 170 loop detectors, 1 July – 31 August 2016, 5-minute flow / occupancy / speed, plus sensor distances. Released as a benchmark with ASTGCN (Guo et al., AAAI 2019). Split: 43 days train, 7 validation, 12 test.

The map layout is computed from road distances (PeMS08 has no GPS coordinates). The signal planner is an illustrative junction built from the four busiest detectors of a zone.

## Limitations and next steps

- Evaluated on US highway data; next step is a pilot with Indian city controller or camera counts.
- The model uses each sensor's own history; spatio-temporal graph models are the next upgrade.
- Network mode waits for all registered zones each round; production secure aggregation adds dropout recovery.
- Strong differential privacy needs many participants (see `privacy_scale` in the results).

## References

1. McMahan et al. Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS 2017.
2. Li, T. et al. Federated Optimization in Heterogeneous Networks. MLSys 2020.
3. Bonawitz et al. Practical Secure Aggregation for Privacy-Preserving Machine Learning. ACM CCS 2017.
4. Mironov. Rényi Differential Privacy. IEEE CSF 2017.
5. Guo et al. Attention Based Spatial-Temporal Graph Convolutional Networks for Traffic Flow Forecasting. AAAI 2019.
6. Webster. Traffic Signal Settings. Road Research Technical Paper 39, 1958.

## Team

Team NeuroForge · Siddiqui Tabish Javed · Mentor: Dr Zainab Mirza

Licensed under the MIT License.
