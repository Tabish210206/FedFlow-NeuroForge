# India Pilot workspace: setup, data format, features, status

## What was added
A second workspace next to the PeMS08 benchmark. It takes any city's traffic CSV and runs it through the **same Python federated engine** (`ml/fedflow/fl.py`).

```
CSV upload → validation → preprocessing → sensor mapping → zones → clients → federated training
          → secure aggregation → forecasting → dashboard (comparison, digital twin, signals, reports)
```

| Layer | Files |
|---|---|
| Generic dataset (`CityDataset`; `PeMS` is a subclass) | `ml/fedflow/data.py` |
| CSV adapter: mapping, validation, resampling, gaps, split, zones, processed export | `ml/fedflow/adapter.py` |
| Synthetic demo generator (always labelled) | `ml/fedflow/demo_data.py` |
| Workspaces, training jobs, forecasts, twin, signals, reports | `ml/fedflow/workspace.py` |
| Webster + HCM signal logic (port of the Signal Planner) | `ml/fedflow/signals.py` |
| HTTP API | `ml/api.py` |
| Data-quality profile for the validation dashboard | `ml/fedflow/quality.py` |
| Stand-alone UI served by the API (`/ui`, no build step) | `ml/static/india_pilot.html` |
| React India Pilot (native, no iframe) | `web/src/pages/IndiaPilot.tsx`, `web/src/pilot/*` |
| Synthetic sample CSVs and their generator | `ml/samples/` |
| Tests | `ml/tests/test_core.py`, `test_city_api.py`, `test_samples.py`, `baseline_pems.py` |

## Two environments (keep them distinct when you present)
1. **Browser simulator**: the existing tabs. JavaScript, PeMS08, runs offline.
2. **Python backend**: the India Pilot tab and the USA workspace inside it. NumPy training through `api.py`. If the API is not running, the tab says so and shows the start command. It never falls back to the simulator silently.

## What changed in this version

| Area | Change |
|---|---|
| Live training flicker | The React tab is now a native React app (no iframe). Polling only appends events; every element keeps a stable key and charts have animation off. Each round's broadcast → train → upload → secure sum → update animation is keyed by round, so it plays once per round instead of restarting. Measured in a browser: 0 cards torn down during a full run. The stand-alone `/ui` page now updates only its live panel (2 full renders per run instead of one every 0.4 s, no fade replay). |
| Demo pacing | Optional `pace_ms` (UI toggle, 650 ms): the engine waits between rounds so each stage can be followed. Metrics are identical with and without it (tested); pauses are excluded from reported durations. |
| Model comparison / Digital twin / Signal engine | Were losing state: the iframe reloaded on every section click, and trained models lived only in memory, so after an API restart all three showed "Train a model first". Models and results are now saved to `ml/workspaces/<city>/` and restored on start when the dataset fingerprint matches; any rebuild or zone change deletes them. All three views rebuilt in React. |
| Data validation | New dashboard: quality score (formula shown), cell accounting, row funnel, completeness heatmap sensor × day (as uploaded / after cleaning, split bands), weekly rhythm heatmap day × hour, weekday vs weekend profile, value histogram, daily volume with anomalous days flagged, lowest-coverage sensors. |
| Zones & sensor map | North-up map from coordinates (equirectangular, scale bar, compass), zone regions, glowing corridors with animated flow, junctions drawn as four-approach glyphs; colour by zone / demand / coverage; client cards with average-day sparkline and data share. |
| Digital twin | Opens on a weekday 09:00 in the held-out test period; replay, horizon switch, zone now→predicted bars, early warnings, observed-vs-predicted series, next-hour forecast vs actual. |
| Signal engine | Animated signal heads running each recommended cycle, phase ring, approach demand now→predicted, delay chart, vehicle-hours of delay (simulated), selectable fixed-plan cycle and time. |
| Command Centre (PeMS) | City demand chart fixed (the day started at 23:00 because "today" mixed test-relative and absolute steps) and rebuilt: observed demand stacked by zone, rest of day, typical same-type day, federated next-hour forecast, now marker, KPI strip. |
| Bugs found by the sample files | (1) ISO dates (`2025-08-04`) were parsed day-first by pandas (→ 8 April; days after the 12th became unreadable), so any ISO-dated upload was corrupted. ISO dates are now always year-month-day; explicit offsets are converted to IST. (2) The sensor column guess picked `junction` over `detector_id`, merging four detectors into one. (3) A dataset where every sensor was dropped crashed with `KeyError`; it now returns a clear message. |
| Samples | Three synthetic CSVs (clean 4-week, messy 2-week, wide 15-min), served at `GET /api/samples`, loadable with one click, labelled *SYNTHETIC SAMPLE FILE* everywhere. |

## Setup
```bash
cd ml
pip install -r requirements.txt          # numpy scipy pandas scikit-learn flask matplotlib
python api.py                             # http://127.0.0.1:8001  (UI at /ui)
# optional React app
cd ../web && npm install && npm run dev  # http://localhost:5173 -> "India Pilot" tab
```
Environment (see `.env.example`): `FEDFLOW_CORS` comma-separated allowed origins (default: the Vite dev ports); `VITE_API_BASE` API URL used by the React tab (default `http://127.0.0.1:8001`). No secrets are used. The API binds to `127.0.0.1`; do not expose it publicly without adding authentication.

## Dataset format
**Long (recommended)**: one row per reading.

| column | required | notes |
|---|---|---|
| timestamp | yes | any pandas-parseable format; day-first by default (dd/mm/yyyy) |
| sensor_id | yes | detector, junction or approach id |
| flow | yes | vehicle count per interval (not a rate) |
| corridor / zone | no | gives the clients (agencies, corridors) |
| junction_id, approach (N/S/E/W) | no | groups approaches into a junction for the signal engine |
| lat, lon | no | map positions; otherwise a ring layout is used |
| speed | no | read and kept, not used by the models |

**Wide**: `timestamp` plus one column per sensor. Templates: `GET /api/templates/long_full`, `/api/templates/wide`.

Rules enforced by `adapter.py` (each reported in the validation card): at least 3 days of history (7+ recommended; 4+ weeks ideal), at least 2 sensors and 2 zones, ≥ 200 usable training windows per zone, sampling interval that divides 24 h (1, 5, 10, 15, 30, 60 min…), duplicates combined (mean/sum/first), negatives and non-numbers treated as missing, sensors with < 50% coverage dropped, gaps ≤ 3 steps interpolated, longer gaps kept missing and **excluded from every training and evaluation window**, > 30% missing blocks the build. Optional resampling to a coarser interval. Chronological split (default 70 / 15 / 15), z-score from training data only.

Horizons follow the interval: five-minute data gives +5, +15, +30, +60 min; 15-minute data gives +15, +45, +90, +180 min (labels are computed, not hard-coded).

## API
`GET /api/cities` · `GET /api/samples`, `GET /api/samples/<name>` · `GET|POST /api/cities/<city>/…` : `demo`, `upload` (multipart `file`), `sample/<name>` (POST, same path as upload), `validate` (report + quality), `quality`, `build`, `PUT zones`, `DELETE data`, `train` (async job; optional `pace_ms`), `GET /api/jobs/<id>?since=n` (real training events), `results`, `twin?t=`, `series?sensor=&h=`, `signals?h=&lanes=`, `report/{results.json|comparison.csv|report.md|forecasts.csv|processed.csv}`, and (finals build) `junctions`, `POST whatif`, `explain`, `signal_control` — see docs/FINALS_BUILD.md. Cities: `usa` (PeMS08, read-only, max 30 rounds) and `mumbai` (pilot).

## Honesty rules built in
* Demo data is labelled **SYNTHETIC DEMONSTRATION DATA** in every view, report and export. Uploaded data is labelled "uploaded, not verified by FedFlow". The demo cannot overwrite uploaded data.
* Metrics are computed by running the models on windows not used for training or selection. `test_city_api.py` recomputes FedAvg MAE independently and checks it matches.
* A failed job shows **failed** with the error and no results (tested by injecting a failure).
* Signal recommendations are labelled **SIMULATED**. The digital twin separates *observed*, *historical replay* (model sees only data before the cursor) and *latest* (forecast beyond the last reading). The congestion index is relative to each sensor's own 95th percentile in training, not road capacity.
* Secure aggregation is a single-machine simulation of the protocol (masks cancel; checked in tests). Differential privacy is client-level with an RDP accountant. Updates are **not** a formal privacy guarantee for the raw readings.
* The Mumbai synthetic data has notional corridor names and positions. Nothing is claimed about real Mumbai traffic, government feeds or deployments.

## Regression check and test results (this version)
* `ml/tests/test_core.py`: 4/4 pass (gradient checks MLP and GRU, secure-aggregation masks cancel, privacy accountant).
* `ml/tests/test_city_api.py`: 8/8 pass.
* `ml/tests/test_samples.py` (new): all three samples go upload → validate → build → train → twin → signals → all five reports; messy-file faults are reported; models restore after a simulated restart and are invalidated by a zone change; pacing leaves metrics identical.
* PeMS08: `python tests/baseline_pems.py . out.json` compared with `tests/baseline_pems_reference.json` (made from the original code): **identical** (zones, layout, MLP-FedAvg, GRU-FedProx with clip/noise/dropout, centralised, local-only, baselines, final weight hashes). No numerical difference.
* `run_experiments.py --quick` ran end to end in a scratch copy (85 s; the shipped `ml/results/` and `web/public/data/` were **not** regenerated, so published benchmark numbers are unchanged). `server.py` + 2 × `client.py` ran 3 networked rounds successfully.
* `npm run build` and `tsc -b` pass. The full Mumbai flow was driven in headless Chromium (1500 px wide) with no console errors.

Results on the samples (6 rounds, 15 local steps; MAE in vehicles per interval; synthetic data, says nothing about real Mumbai):

| Sample | Sensors / zones | FedAvg | Local-only | Centralised | Hist. average |
|---|---|---|---|---|---|
| clean 4-week, 5-min | 40 / 5 | 6.85 | 7.18 | 6.58 | 7.45 |
| messy 2-week, 5-min | 23 / 3 (1 dropped) | 6.93 | 7.10 | 6.85 | 8.94 |
| wide 15-min | 24 / 4 (auto) | 17.19 | 18.33 | 14.06 | **15.42** |

On the 15-minute wide file, 6 rounds are not enough: FedAvg is still worse than the historical average. The comparison page shows this as it is; use more rounds (e.g. 30) for that file.

## Not tested / limits (read before the demo)
* Browsers: Chromium only (headless, desktop width 1500 px). Safari, Firefox and phone layouts were not checked.
* `npm run dev` (Vite dev server with the `/api` proxy) was not run here; `npm run build` served by `api.py` was. The proxy is configured in `vite.config.ts`.
* Long experiment scripts in full mode (`run_experiments.py` without `--quick`, `run_scenarios.py`, `run_iid.py`) were not re-run; `demo_network.sh` with 3 clients was not run (2 clients were).
* The digital twin replay and signal animation were checked visually in screenshots, not for long sessions.
* Upload of the 25 MB sample through the browser's file picker was not tested; the same file was loaded through the API path that uploads use.
* Real Mumbai or other Indian traffic data has never been run. Signal recommendations are simulated, not field-validated.

## Implemented vs pending
| Item | Status |
|---|---|
| Generic dataset interface, PeMS unchanged | Done, verified |
| CSV upload, validation, mapping, preprocessing, resampling, splits | Done, tested (messy CSV, wide, 15-min resample) |
| Sensor→zone mapping: column, manual map, automatic clustering; admin zone editor | Done |
| Training through the existing engine (FedAvg, FedProx, local, centralised, baselines, dropout, clip, DP, secure aggregation) | Done, tested |
| Live training view driven by real engine events | Done (React and stand-alone UI), no flicker |
| Per-zone, per-sensor, per-horizon metrics, bytes, duration | Done |
| Digital twin (replay, latest, +5/+15/+30/+60 or interval equivalent) | Done |
| Signal recommendation vs fixed plan | Done (simulated) |
| Report downloads | Done |
| Native React India Pilot (all seven views) | Done, built and browser-tested |
| Trained models survive API restart | Done (fingerprint-checked) |
| Data-quality dashboard | Done |
| Training on a road graph for uploaded data | Not supported: zones come from your mapping or demand-pattern clustering |
| Authentication, multi-user workspaces | Not implemented (single local user) |
| Real Mumbai data | Not available. Needs an agency agreement |
