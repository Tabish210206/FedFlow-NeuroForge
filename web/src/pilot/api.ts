// Client for the Python city API (ml/api.py). Same origin by default: the Vite dev server proxies /api to
// http://127.0.0.1:8001 (vite.config.ts), and `python api.py` serves the built app itself. Set VITE_API_BASE
// only when the app is hosted somewhere else.
const envBase = (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE ?? ''
const savedBase = (() => { try { return localStorage.getItem('fedflow.api') ?? '' } catch { return '' } })()
/** Settings page override (localStorage 'fedflow.api') > VITE_API_BASE > same origin. */
export const API_BASE: string = (savedBase || envBase).replace(/\/$/, '')

export class ApiError extends Error {}

export async function api<T = unknown>(path: string, opts: RequestInit & { json?: unknown } = {}): Promise<T> {
  const o: RequestInit = { ...opts }
  if (opts.json !== undefined) {
    o.method = o.method || 'POST'
    o.headers = { 'Content-Type': 'application/json' }
    o.body = JSON.stringify(opts.json)
  }
  delete (o as { json?: unknown }).json
  let r: Response
  try {
    r = await fetch(`${API_BASE}/api${path}`, o)
  } catch {
    throw new ApiError('Cannot reach the FedFlow API. Is `python api.py` running?')
  }
  const j = await r.json().catch(() => ({}))
  if (!r.ok) throw new ApiError((j as { error?: string }).error || `Request failed (${r.status})`)
  return j as T
}
export const url = (path: string) => `${API_BASE}/api${path}`

// ------------------------------------------------------------------ types (mirror workspace.py / quality.py)
export type Provenance = 'none' | 'benchmark' | 'synthetic_demo' | 'synthetic_sample' | 'uploaded'
export type Report = {
  ok: boolean; errors: string[]; warnings: string[]; rows_read?: number; rows_used?: number; bad_timestamps?: number; duplicates?: number
  non_numeric?: number; negative?: number; sensors: number; sensors_dropped?: string[]; interval_min: number; detected_interval_min?: number
  steps: number; steps_per_day: number; days: number; start: string | null; end: string | null; missing_after_cleaning_pct: number
  interpolated?: number; split: { train_days: number; val_days: number; test_days: number }
}
export type Quality = {
  missing: { sensors: string[]; days: string[]; split: string[]; raw: number[][]; final: number[][]; shown: number; total: number }
  heat: { dows: string[]; values: (number | null)[][]; unit: string }
  profile: { weekday: (number | null)[]; weekend: (number | null)[] }
  hist: { edges: number[]; counts: number[]; p50: number | null; p95: number | null; max: number | null; zeros_pct: number | null }
  sensors: { id: string; coverage: number; raw_coverage: number; mean: number | null }[]
  daily: { day: string; dow: string; total: number; missing_pct: number; split: string }[]
  anomalies: { day: string; dow: string; total: number; typical: number; change_pct: number }[]
  funnel: { stage: string; n: number }[] | null
  grid: { cells: number; observed: number; interpolated: number; missing: number }
  score: { value: number; parts: Record<string, number>; formula: string }
}
export type Zone = { zone: number; name: string; sensors: string[]; n_sensors: number; train_windows: number; raw_kb_per_day: number }
export type SensorRow = { id: string; zone: number; mean: number; p95: number; coverage: number; x: number; y: number; junction: string | null; approach: string | null; lat: number | null; lon: number | null }
export type MapGeo = {
  kind: 'road_graph' | 'junctions' | 'nearest' | 'none'; edges: [number, number][]
  junctions: { id: string; x: number; y: number; zone: number; sensors: number[] }[]
  corridors: { zone: number; path: [number, number][] }[]; bbox: number[] | null
}
export type Summary = {
  city: string; label: string; kind: 'benchmark' | 'pilot'; provenance: Provenance; source: string; has_data: boolean; has_raw: boolean; data_label: string
  report?: Report; interval_min?: number; sensors?: number; steps?: number; t_train?: number; t_val?: number; zone_how?: string; zones?: Zone[]
  horizons?: string[]; has_graph?: boolean; has_coords?: boolean; trained?: string[]; sensor_table?: SensorRow[]; map?: MapGeo
  charts?: { daily_profile: { step_min: number; zones: (number | null)[][]; names: string[] }; daily: { day: number; dow: number; total: number; missing_pct: number; split: string }[] }
  last_run?: { finished_at: string; restored: boolean; fedavg_mae: number | null } | null
}
export type CityConfig = Record<string, string | number | boolean | Record<string, string[]>>
export type Upload = { source: string; preview: { columns: string[]; rows: number; head: unknown[][] }; suggested: CityConfig }
export type Validation = { report: Report; quality: Quality | null }

export type Metric = { mae: number; rmse: number; mape: number }
export type MethodResult = Record<string, Metric | unknown> & {
  avg: Metric; label: string; federated: boolean; rounds: number; bytes_up: number; bytes_total: number; duration_s: number; dataset_windows: number
  history?: { round: number; val_mae: number; val_rmse: number; loss: number; clients: number }[]
  per_zone?: Record<string, { mae: number; rmse: number; mape: number; sensors: number }>; per_sensor?: Record<string, number | null>
}
export type Results = {
  meta: {
    sensors: number; zones: number; interval_min: number; model: string; params: number; bytes_per_update: number; test_steps: number
    zone_names: string[]; horizon_labels: string[]; train_windows: number; test_windows: number; raw_bytes_centralised: number
    privacy: { clip: number; noise: number; secure_agg: boolean; dp_epsilon: number | null; note: string }; config: Record<string, unknown>; data_label: string
  }
  methods: Record<string, MethodResult>
  baselines: Record<'historical_average' | 'last_value', Record<string, Metric> & { avg: Metric }>
  finished_at: string; restored_from_disk?: boolean
}
export type JobEvent = { seq: number; t: number; type: string; method?: string; round?: number; client?: number; loss?: number; update_norm?: number; clipped?: boolean
  clients?: number[]; offline?: number[]; broadcast_bytes?: number; val_mae?: number; val_rmse?: number; bytes_up?: number; label?: string; mae?: number; error?: string
  secure_agg?: boolean; agg_norm?: number; n?: number; params?: number; rounds?: number; methods?: string[] }
export type Job = { id: string; status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'; error: string | null; config: Record<string, number | string | boolean | string[]>
  events: JobEvent[]; next: number; elapsed_s: number; result: Results | null }

export type TwinNode = { id: string; zone: number; observed: number | null; capacity_ref: number; forecast: number[]; forecast_ok: boolean; index_now: number | null; index_h: number[]; truth: (number | null)[] }
export type Twin = { t: number; time: string; mode: 'live_latest' | 'historical_replay'; phase: string; horizons: string[]; max_t: number; min_t: number; t_val: number; t_train: number
  steps_per_day: number; nodes: TwinNode[]; legend: Record<string, string> }
export type Series = { sensor: string; horizon: string; t: number[]; time0: string; predicted: (number | null)[]; observed: (number | null)[]; t_val: number; note: string }
export type Junction = { junction: string; zone: string; approaches: string[]; current_vph: number[]; predicted_vph: number[]; assumed_four_way: boolean; scored_on: string
  delay_change_pct: number; adaptive: { cycle_s: number; green_s: number[]; delay_s: number; critical_ratio: number }; fixed: { cycle_s: number; green_s: number[]; delay_s: number } }
export type Signals = { t: number; time: string; horizon: string; junctions: Junction[]; mean_delay_change_pct: number; label: string
  assumptions: { fixed_cycle_s: number; lost_time_s: number; saturation_vph_per_lane: number; lanes_per_approach: number; delay_model: string; single_detector_rule: string } }
export type Sample = { name: string; bytes: number; info: string; synthetic: boolean }

export const fmt = (v: number | null | undefined, d = 2) => (v == null || !Number.isFinite(v) ? '–' : Number(v).toFixed(d))
export const bytes = (b: number) => (b > 1e9 ? `${(b / 1e9).toFixed(2)} GB` : b > 1e6 ? `${(b / 1e6).toFixed(2)} MB` : b > 1e3 ? `${(b / 1e3).toFixed(1)} KB` : `${Math.round(b)} B`)
/** First weekday 09:00 in the held-out test period (a morning peak with known outcomes), else null. */
export function peakStep(s: { report?: { start: string | null }; interval_min?: number; t_val?: number; steps?: number } | null, hour = 9): number | null {
  if (!s?.report?.start || !s.interval_min || s.t_val == null || !s.steps) return null
  const iv = s.interval_min, spd = 1440 / iv, start = new Date(s.report.start.replace(' ', 'T'))
  for (let t = s.t_val + 12; t < s.steps - 12; t++) {
    if ((t % spd) * iv !== hour * 60) continue
    const dow = new Date(start.getTime() + Math.floor(t / spd) * 86400000).getDay()
    if (dow >= 1 && dow <= 5) return t
  }
  return null
}
export const PILOT_COLORS = ['#38bdf8', '#a78bfa', '#34d399', '#f472b6', '#fbbf24', '#fb923c', '#60a5fa', '#2dd4bf', '#e879f9', '#a3e635']
export const zc = (i: number) => PILOT_COLORS[i % PILOT_COLORS.length]
