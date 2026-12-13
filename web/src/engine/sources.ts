// One interface, two engines: the PeMS08 replay runs in the browser (engine/insights.ts), any India Pilot workspace
// runs on the Python API (ml/fedflow/insights.py). Both return the same JSON shapes.
import { api } from '../pilot/api'
import type { Explain, JunctionInfo, PemsInsights, ScenarioId, SignalControl, WhatIf } from './insights'

export type Source = { kind: 'pems' } | { kind: 'api'; city: string }
export const sourceKey = (s: Source) => (s.kind === 'pems' ? 'pems' : `api:${s.city}`)
export const parseSource = (k: string): Source => (k.startsWith('api:') ? { kind: 'api', city: k.slice(4) } : { kind: 'pems' })

export type ApiSummary = {
  provenance: string; data_label: string; has_data: boolean; trained: string[]; interval_min: number; steps: number; t_train: number; t_val: number
  horizons: string[]; report: { start: string | null }; sensor_table: { id: string; zone: number; p95: number }[]; zones: { zone: number; name: string; sensors: string[] }[]
}
export type ApiState = { ok: true; summary: ApiSummary } | { ok: false; reason: 'offline' | 'nodata' | 'untrained'; message: string }

export async function apiState(city: string): Promise<ApiState> {
  let s: ApiSummary
  try { s = await api<ApiSummary>(`/cities/${city}`) } catch (e) { return { ok: false, reason: 'offline', message: String((e as Error).message) } }
  if (!s.has_data) return { ok: false, reason: 'nodata', message: 'No dataset in this workspace yet. Open India Pilot, upload a CSV (or load the synthetic demo) and build it.' }
  if (!s.trained?.includes('fedavg')) return { ok: false, reason: 'untrained', message: 'The dataset is ready but no federated model is trained yet. Open India Pilot → Train and run FedAvg.' }
  return { ok: true, summary: s }
}

/** Timestamp label for a step of an API workspace. */
export function apiTime(s: ApiSummary, t: number) {
  if (!s.report.start) return `step ${t}`
  const d = new Date(new Date(s.report.start.replace(' ', 'T')).getTime() + t * s.interval_min * 60000)
  return `${d.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' })} · ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}
/** First held-out step at about 09:00 (a morning peak to start the demo on). */
export function apiDefaultT(s: ApiSummary) {
  const perDay = Math.round(1440 / s.interval_min)
  if (!s.report.start) return s.t_val + 12
  const st = new Date(s.report.start.replace(' ', 'T'))
  const minuteOfDay = st.getHours() * 60 + st.getMinutes()
  for (let t = s.t_val + 12; t < s.steps; t++) { const m = (minuteOfDay + t * s.interval_min) % 1440; if (m >= 9 * 60 && m < 9 * 60 + s.interval_min) return t }
  return Math.min(s.steps, s.t_val + perDay / 2)
}

export async function junctions(src: Source, pems: PemsInsights): Promise<JunctionInfo[]> {
  if (src.kind === 'pems') return pems.junctions()
  return (await api<{ junctions: JunctionInfo[] }>(`/cities/${src.city}/junctions`)).junctions
}
export async function whatif(src: Source, pems: PemsInsights, a: { junction?: string; t: number; scenario: ScenarioId; intensity?: number; target?: number; h?: number }): Promise<WhatIf> {
  if (src.kind === 'pems') return pems.whatif(a.junction, a.t, a.scenario, a.intensity, a.target ?? 0, a.h ?? 1)
  return api<WhatIf>(`/cities/${src.city}/whatif`, { json: a })
}
export async function explain(src: Source, pems: PemsInsights, a: { sensor: string; t: number; h?: number }): Promise<Explain> {
  if (src.kind === 'pems') return pems.explain(Number(a.sensor), a.t, a.h ?? 2)
  return api<Explain>(`/cities/${src.city}/explain?sensor=${encodeURIComponent(a.sensor)}&t=${a.t}&h=${a.h ?? 2}`)
}
export async function signalControl(src: Source, pems: PemsInsights, a: { t: number; h?: number; fixed?: number }): Promise<SignalControl> {
  if (src.kind === 'pems') return pems.signalControl(a.t, a.h ?? 1, a.fixed ?? 120)
  return api<SignalControl>(`/cities/${src.city}/signal_control?t=${a.t}&h=${a.h ?? 1}&fixed_cycle=${a.fixed ?? 120}`)
}
