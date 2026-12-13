# FedFlow · Grand Finals build (NeuroForge)

What changed for the AIORI 3 Grand Finals (IIT Jammu, 17 Dec 2026), how to run it, and what is and is not verified.

## 1. New in this build

| Area | What it does | Where |
|---|---|---|
| Command-centre UI | Sidebar navigation (Home, Digital Twin, Signal Control, Simulations, Explainability, Federated Learning, India Pilot, Reports, Settings), dark navy glass theme, live IST clock. All original pages kept; old links (`#command`, `#studio`, …) still work. | `web/src/App.tsx`, `index.css`, `ui.tsx` |
| Home | Isometric digital twin of a junction (canvas, no 3D library), KPI strip (volume, **measured** speed, congestion, CO₂ estimate, sensor network), live adaptive signal panel, city map, federated-learning progress, quick what-if, quick explanation, analytics, HCM level of service, early warnings. | `pages/Home.tsx`, `components/IsoTwin.tsx`, `components/charts.tsx` |
| What-if simulator | 6 scenarios (peak surge, density, one-direction surge, accident, blockage, reduced capacity/waterlogging). Perturbs the real inputs, runs the trained FedAvg model, re-optimises the signals, reports congestion, waiting time, queue, flow, travel time, improvement and neighbour impact. Two twins: before / after. | `pages/Simulations.tsx`, `engine/insights.ts`, `ml/fedflow/insights.py` |
| Explainability | Exact Shapley values over 4 input groups, per-minute attribution, sensitivity test, zone-wise congestion, vehicle density (measured occupancy/speed), signal decision reasoning (delay-vs-cycle curve), plain-language reasons. | `pages/Explainability.tsx` |
| Adaptive signal intelligence | Every junction: forecast demand → optimised cycle and green split → HCM delay and queue, fixed vs adaptive, priority ranking by pressure, two twins with identical arrivals, through-the-day chart. | `pages/SignalControl.tsx` |
| Reports & Settings | CSV/JSON/Markdown exports; API address setting (for Netlify), driving side, vehicle mix, animation speed. | `pages/Reports.tsx`, `pages/Settings.tsx` |
| India Pilot link-up | After training, one click opens the three new views on the uploaded city (Python engine). | `pages/IndiaPilot.tsx` |
| India Pilot city dashboard | New first tab: one-click “Run the full pipeline” (load → validate/build with the detected mapping → train FedAvg, FedProx, local, centralised), live progress, city KPIs, average day per corridor, daily volume with the split, accuracy league, per-corridor alone vs federated, learning curve. Endpoint `POST /api/cities/<city>/quickstart` `{sample?, rounds?, local_steps?, pace_ms?, methods?}`. | `pilot/CityDashboard.tsx`, `ml/api.py` |
| Measured speed/occupancy | `web/public/data/test_speed_occ.json` exported from PeMS08 by `ml/export_extra_assets.py`. | |
| Netlify | `netlify.toml` at the repo root; `npm run build:netlify`. | |

## 2. Two engines, one result format
* **Browser** (`web/src/engine/insights.ts`): PeMS08 replay, works offline and on Netlify.
* **Python** (`ml/fedflow/insights.py` through `ml/api.py`): any India Pilot workspace (uploaded CSV).
Both use the same formulas and return the same JSON. Checked: identical signal plans, GRU outputs and Shapley values to the last printed digit on fixed inputs.

## 3. New API endpoints (all `GET` unless noted; city = `mumbai` or `usa`)
| Endpoint | Returns |
|---|---|
| `/api/cities/<city>/junctions` | junctions (from `junction_id`/`approach` columns, else one per detector) and the scenario catalogue |
| `POST /api/cities/<city>/whatif` body `{junction, t, scenario, intensity 0–1, target, h}` | before/after demand, adaptive and fixed plans, delay, queue, congestion %, travel time, neighbours, assumptions |
| `/api/cities/<city>/explain?sensor=&t=&h=` | forecast, Shapley factors, lag attributions, sensitivity, reasons |
| `/api/cities/<city>/signal_control?t=&h=&fixed_cycle=` | all junctions ranked by pressure with adaptive vs fixed |
Errors (no data, no trained model, bad scenario, intensity outside 0–1) return HTTP 400 with a message. All outputs carry `label: SIMULATED …` and the dataset `provenance`.

CORS: `FEDFLOW_CORS` accepts wildcards, e.g. `FEDFLOW_CORS="https://*.netlify.app,http://localhost:5173"`. Chrome's private-network preflight is answered.

## 4. Formulas and assumptions (shown in the app as well)
* Demand = FedAvg forecast at the chosen horizon. PeMS08 junctions are illustrative: the 4 busiest detectors of a zone are N, S, E, W, each carrying ¼ of the detector flow.
* Saturation 1800 veh/h/lane; lanes sized to serve the normal peak with about half the green; 2 phases; 10 s lost time; 7 s minimum green.
* Optimiser: cycle 40–150 s (5 s steps) × green split (Webster start, then 1 s steps) minimising HCM 2000 control delay; the running plan is kept if nothing beats it.
* Queue: HCM 2000 back of queue (arrivals in red + overflow term), 7 m per vehicle. Travel time: 500 m at 40 km/h + delay. CO₂: 0.65 g per vehicle-second of delay avoided (idling estimate).
* Scenarios: see the `what` text of each scenario (API and UI).
* Explanations: Shapley values against a fixed reference input (lags at the training mean, 12:00, weekday). They explain the model, not the cause of traffic.

## 5. Tests (run from `ml/`)
```
python tests/test_core.py        # 4/4
python tests/test_city_api.py    # 8/8 (includes test_real_upload_replaces_demo_and_survives_restart)
python tests/test_samples.py     # three sample CSVs end to end
python tests/test_insights.py    # 6/6 new (incl. one-click quickstart): formulas, Shapley, all scenarios, explain = twin forecast, signal ranking, PeMS workspace
python tests/baseline_pems.py . /tmp/now.json   # then compare with tests/baseline_pems_reference.json: identical
```
All of these passed on this build. Frontend: bundled and driven in headless Chrome at 1366×768, 1600×1000 and 1920×1080 through every page and the main buttons, with the Python API on the Mumbai sample: no console errors, no horizontal overflow, all four downloads produced.

**Not verified here** (no npm registry in the build environment): `npm install` and the real `tsc -b && vite build`. The code was type-checked with TypeScript 6 in strict mode against stand-in type declarations and bundled with esbuild. Run `npm run build` once on your laptop; if the `tsc` step complains, `npm run build:netlify` (Vite only) still produces the site.

## 6. Run
```
# backend
cd ml && pip install -r requirements.txt && python api.py          # http://127.0.0.1:8001
# frontend (second terminal)
cd web && npm install && npm run dev                                # http://localhost:5173
# single-server demo: build once, then api.py serves everything
cd web && npm run build && cd ../ml && python api.py                # open http://127.0.0.1:8001
```
Node 20.19+ (22 LTS recommended; Node 26 is fine). Python 3.10+.
