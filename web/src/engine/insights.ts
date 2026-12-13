// Decision intelligence in the browser: what-if scenarios, explanations and adaptive signal control for the
// PeMS08 replay. Same formulas and same output shapes as ml/fedflow/insights.py (which serves the India Pilot
// workspaces through the Python API). Nothing here trains a model: every forecast comes from the trained FedAvg
// GRU (web/public/data/gru_weights.json); delays and queues come from Webster (1958) and HCM 2000 formulas.
import { HORIZONS, LAGS, STEPS_PER_DAY, stepLabel, timeFeats, type Assets } from './data'
import type { GRU } from './models'

export const LOST = 10
export const SAT = 1800
const T_AN = 0.25
export const VEH_LEN_M = 7
const SEGMENT_M = 500
const FREE_KMH = 40
export const CO2_G_PER_VEH_S = 0.65
const MAX_DELAY_S = 1800
const LANE_SIZING_VPH = 900
export const LABEL = 'SIMULATED: trained FedAvg model + Webster/HCM 2000 formulas. Not field-validated; no signal hardware is controlled.'

export type ScenarioId = 'peak_hour' | 'density' | 'directional' | 'accident' | 'blockage' | 'capacity'
export const SCENARIOS: Record<ScenarioId, { label: string; kind: 'demand' | 'capacity'; def: number; what: string; targeted: boolean }> = {
  peak_hour: { label: 'Peak-hour surge', kind: 'demand', def: 0.3, targeted: false, what: 'Recent demand on every approach ramps up by the intensity (oldest lag +0, latest lag +intensity). The model then forecasts from these inputs.' },
  density: { label: 'Increased vehicle density', kind: 'demand', def: 0.25, targeted: false, what: 'Every recent reading on every approach is multiplied by (1 + intensity).' },
  directional: { label: 'Surge from one direction', kind: 'demand', def: 0.5, targeted: true, what: 'Recent readings of the target approach are multiplied by (1 + intensity).' },
  accident: { label: 'Accident at the junction', kind: 'capacity', def: 0.5, targeted: true, what: 'Target approach loses `intensity` of its saturation flow (0.5 = one of two lanes blocked); other approaches lose 5% (rubber-necking); 30% x intensity of the target demand diverts to neighbouring roads.' },
  blockage: { label: 'Road blockage', kind: 'capacity', def: 0.95, targeted: true, what: 'Target approach loses `intensity` of its saturation flow; 70% x intensity of its demand diverts to neighbouring roads.' },
  capacity: { label: 'Reduced capacity (roadworks / waterlogging)', kind: 'capacity', def: 0.3, targeted: false, what: 'Every approach loses `intensity` of its saturation flow (lane closures, waterlogging, slow traffic).' },
}

const r1 = (x: number, n = 1) => { const k = 10 ** n; return Math.round(x * k) / k }

// ------------------------------------------------------------------ traffic engineering
export function avgDelaySimple(q: number[], s: number[], C: number, g: number[]) {
  let tot = 0, n = 0
  for (let i = 0; i < q.length; i++) {
    const lam = g[i] / C, cap = s[i] * lam
    if (cap <= 0) continue
    const x = q[i] / cap
    const d1 = (0.5 * C * (1 - lam) ** 2) / (1 - Math.min(1, x) * lam)
    const d2 = 900 * T_AN * ((x - 1) + Math.sqrt((x - 1) ** 2 + (8 * 0.5 * x) / (cap * T_AN)))
    tot += (d1 + d2) * q[i]; n += q[i]
  }
  return n > 0 ? tot / n : 0
}

export type ApproachMetrics = { x: number; delay_s: number; queue_veh: number; queue_m: number; capacity_vph: number }
export function approachMetrics(q: number, s: number, C: number, g: number, lanes: number): ApproachMetrics {
  const lam = g / C, cap = s * lam
  if (cap <= 0 || q <= 0) return { x: 0, delay_s: 0, queue_veh: 0, queue_m: 0, capacity_vph: cap }
  const x = q / cap
  const d1 = (0.5 * C * (1 - lam) ** 2) / (1 - Math.min(1, x) * lam)
  const root = (x - 1) + Math.sqrt((x - 1) ** 2 + (8 * 0.5 * x) / (cap * T_AN))
  const d = Math.min(d1 + 900 * T_AN * root, MAX_DELAY_S)
  const qv = (q * (C - g)) / 3600 + Math.max(0.25 * cap * T_AN * root, 0)
  return { x, delay_s: d, queue_veh: qv, queue_m: (qv / Math.max(lanes, 1)) * VEH_LEN_M, capacity_vph: cap }
}

export type Scored = { cycle_s: number; green_s: [number, number]; delay_s: number; max_x: number; queue_veh: number; approaches: ApproachMetrics[] }
export function score(q: number[], s: number[], lanes: number[], ph: number[], C: number, green: number[]): Scored {
  const per = q.map((qv, i) => approachMetrics(qv, s[i], C, green[ph[i]], lanes[i]))
  const tot = q.reduce((a, b) => a + b, 0)
  const delay = tot > 0 ? per.reduce((a, m, i) => a + m.delay_s * q[i], 0) / tot : 0
  return { cycle_s: C, green_s: [r1(green[0]), r1(green[1])], delay_s: delay, max_x: Math.max(...per.map((m) => m.x)), queue_veh: per.reduce((a, m) => a + m.queue_veh, 0), approaches: per }
}

export type CurvePt = { cycle_s: number; delay_s: number }
export function optimise(q: number[], s: number[], ph: number[], incumbent?: [number, number[]]) {
  const y = q.map((v, i) => (s[i] > 0 ? v / s[i] : 9.9))
  const yA = Math.max(0, ...y.filter((_, i) => ph[i] === 0)), yB = Math.max(0, ...y.filter((_, i) => ph[i] === 1))
  const tot = yA + yB
  const curve: CurvePt[] = []
  let best: [number, number, number[]] | null = null
  for (let C = 40; C <= 150; C += 5) {
    const gw = tot > 0 ? (C - LOST) * (yA / tot) : (C - LOST) / 2
    const cands = [Math.min(Math.max(gw, 7), C - LOST - 7)]
    for (let g = 7; g <= Math.floor(C - LOST - 7); g++) cands.push(g)
    let bc: [number, number, number[]] | null = null
    for (const gA of cands) {
      const g = [gA, C - LOST - gA]
      const d = avgDelaySimple(q, s, C, ph.map((p) => g[p]))
      if (!bc || d < bc[1] - 1e-12) bc = [C, d, g]
    }
    curve.push({ cycle_s: C, delay_s: r1(Math.min(bc![1], MAX_DELAY_S), 2) })
    if (!best || bc![1] < best[1] - 1e-12) best = bc
  }
  let kept = false
  if (incumbent) {
    const [Ci, gi] = incumbent
    const di = avgDelaySimple(q, s, Ci, ph.map((p) => gi[p]))
    if (di <= best![1]) { best = [Ci, di, [...gi]]; kept = true }
  }
  const b = best!
  const gwb = tot > 0 ? (b[0] - LOST) * (yA / tot) : (b[0] - LOST) / 2
  return { cycle_s: b[0], green_s: b[2], y_phase: [yA, yB], curve, webster_green_s: [gwb, b[0] - LOST - gwb], kept_incumbent: kept }
}

export function planAndScore(q: number[], s: number[], lanes: number[], ph: number[], qPlan?: number[], fixedCycle = 120, incumbent?: [number, number[]]) {
  const opt = optimise(qPlan ?? q, s, ph, incumbent)
  const adaptive = score(q, s, lanes, ph, opt.cycle_s, opt.green_s)
  const g = (fixedCycle - LOST) / 2
  const fixed = score(q, s, lanes, ph, fixedCycle, [g, g])
  return { adaptive, fixed, y_phase: opt.y_phase, curve: opt.curve, webster_green_s: opt.webster_green_s, kept_incumbent: opt.kept_incumbent }
}

export const travelTime = (delay: number) => SEGMENT_M / (FREE_KMH / 3.6) + delay

export function shapley(f: (mask: boolean[]) => number, n: number) {
  const cache = new Map<string, number>()
  const v = (m: boolean[]) => { const k = m.map((b) => (b ? 1 : 0)).join(''); if (!cache.has(k)) cache.set(k, f(m)); return cache.get(k)! }
  const fact = (k: number): number => (k <= 1 ? 1 : k * fact(k - 1))
  const phi = new Array(n).fill(0)
  for (let i = 0; i < n; i++) {
    const others = [...Array(n).keys()].filter((j) => j !== i)
    for (let mask = 0; mask < 1 << others.length; mask++) {
      const S = others.filter((_, k) => mask & (1 << k))
      const w = (fact(S.length) * fact(n - S.length - 1)) / fact(n)
      const m0 = [...Array(n).keys()].map((j) => S.includes(j))
      const m1 = m0.map((b, j) => b || j === i)
      phi[i] += w * (v(m1) - v(m0))
    }
  }
  return phi as number[]
}

export const phasesOf = (labels: string[]) => labels.map((a, i) => { const c = (a || '').trim().toUpperCase()[0]; return c === 'N' || c === 'S' ? 0 : c === 'E' || c === 'W' ? 1 : i % 2 })

// ------------------------------------------------------------------ result shapes (identical to the Python API)
export type Packed = { cycle_s: number; green_s: number[]; delay_s: number; max_x: number; queue_veh: number; oversaturated: boolean; approaches: { x: number; delay_s: number; queue_veh: number; queue_m: number; capacity_vph: number }[] }
export type Side = { label: string; demand_vph: number[]; saturation_vph: number[]; forecast_total: number[]; adaptive: Packed; fixed: Packed; congestion_pct: number; travel_time_s: number; y_phase: number[]; curve: CurvePt[]; webster_green_s: number[]; kept_incumbent: boolean; unchanged_plan?: Packed }
export type WhatIf = {
  junction: { id: string; zone: string; approaches: string[]; sensors: string[]; lanes: number[]; assumed_four_way: boolean }
  time: string; t: number; horizon: string; horizons: string[]
  scenario: { id: ScenarioId; label: string; intensity: number; target: string; what: string; kind: string }
  before: Side; after: Side
  impact: { delay_change_pct: number; queue_change_veh: number; replan_saving_pct: number; adaptive_vs_fixed_pct: number; co2_saved_kg_15min: number; diverted_vph: number }
  neighbours: { sensor: string; zone: string; before_ratio: number; after_ratio: number; before_flow: number; after_flow: number }[]
  assumptions: Record<string, string | number>
  label: string; provenance: string; method: string
}
export type Explain = {
  sensor: string; zone: string; time: string; t: number; horizon: string; horizons: string[]; unit: string
  forecast: number[]; prediction: number; reference_prediction: number; normal_peak: number; ratio: number; band: string; now: number; trend_pct: number; mae: number | null
  factors: { name: string; contribution: number }[]
  lags: { lag_min: number; flow: number; gradient: number; attribution: number }[]
  sensitivity: { factor: number; forecast: number }[]
  reasons: string[]; method_note: string; label: string; provenance: string; method: string
}
export type SignalRow = {
  id: string; zone: string; approaches: string[]; lanes: number[]; now_vph: number[]; forecast_vph: number[]; adaptive: Packed; fixed: Packed
  delay_saving_pct: number; priority_phase: string; pressure: number; assumed_four_way: boolean; priority_rank: number
}
export type SignalControl = { t: number; time: string; horizon: string; junctions: SignalRow[]; mean_saving_pct: number; label: string; provenance: string; method: string }
export type JunctionInfo = { id: string; name: string; zone: string; approaches: { label: string; sensor: string }[]; assumed_four_way: boolean }

export function pack(sc: Scored): Packed {
  return {
    cycle_s: sc.cycle_s, green_s: sc.green_s, delay_s: r1(sc.delay_s), max_x: r1(sc.max_x, 3), queue_veh: r1(sc.queue_veh), oversaturated: sc.max_x > 1,
    approaches: sc.approaches.map((m) => ({ x: r1(m.x, 3), delay_s: r1(m.delay_s), queue_veh: r1(m.queue_veh), queue_m: r1(m.queue_m), capacity_vph: r1(m.capacity_vph) })),
  }
}

// ------------------------------------------------------------------ the PeMS08 context (browser)
export const zoneLabel = (z: number) => `Zone ${String.fromCharCode(65 + z)}`

/** GRU forward with explicit time features (same as GRUForecaster.featurize in ml/fedflow/models.py). */
export function gruForward(m: GRU, lags: ArrayLike<number>, tod: number, we: number): number[] {
  const { h: H, n: N, P, norm } = m
  const [mu, sd] = norm
  let h = new Float64Array(H)
  const z = new Float64Array(H), r = new Float64Array(H), nn = new Float64Array(H), x = new Float64Array(N)
  const sig = (v: number) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, v))))
  for (let t = 0; t < LAGS; t++) {
    const tt = (((tod + (t - (LAGS - 1)) / 288) % 1) + 1) % 1
    x[0] = (lags[t] - mu) / sd; x[1] = Math.sin(2 * Math.PI * tt); x[2] = Math.cos(2 * Math.PI * tt); x[3] = we
    for (let j = 0; j < H; j++) {
      let az = P.bz[j], ar = P.br[j]
      for (let i = 0; i < N; i++) { az += x[i] * P.Wz[i * H + j]; ar += x[i] * P.Wr[i * H + j] }
      for (let i = 0; i < H; i++) { az += h[i] * P.Uz[i * H + j]; ar += h[i] * P.Ur[i * H + j] }
      z[j] = sig(az); r[j] = sig(ar)
    }
    for (let j = 0; j < H; j++) {
      let an = P.bn[j]
      for (let i = 0; i < N; i++) an += x[i] * P.Wn[i * H + j]
      for (let i = 0; i < H; i++) an += r[i] * h[i] * P.Un[i * H + j]
      nn[j] = Math.tanh(an)
    }
    const hn = new Float64Array(H)
    for (let j = 0; j < H; j++) hn[j] = (1 - z[j]) * nn[j] + z[j] * h[j]
    h = hn
  }
  const O = P.bo.length, out: number[] = []
  for (let o = 0; o < O; o++) { let s = P.bo[o]; for (let i = 0; i < H; i++) s += h[i] * P.Wo[i * O + o]; out.push(Math.max(0, s * sd + mu)) }
  return out
}

export class PemsInsights {
  a: Assets
  m: GRU
  readonly toVph = 12
  readonly horizonsMin = HORIZONS.map((h) => h * 5)
  constructor(a: Assets, m: GRU) { this.a = a; this.m = m }

  get maxT() { return this.a.test.steps - 12 }
  clampT(t: number) { return Math.min(Math.max(Math.round(t), LAGS), this.maxT) }
  lags(i: number, t: number) {
    const row = this.a.test.rows[i]; const out: number[] = []
    for (let k = t - LAGS; k < t; k++) out.push(row[k])
    return out
  }
  feats(t: number) { const step = this.a.test.t0 + t - 1; const f = timeFeats(step); return { tod: f.tod, we: f.weekend } }
  predict(l: number[], tod: number, we: number) { return gruForward(this.m, l, tod, we) }
  time(t: number) { return stepLabel(this.a.test.t0 + t) }
  p95(i: number) { return this.a.network.sensors[i].p95 }
  mae(j: number) { return this.a.results.runs['FedAvg · GRU']?.metrics[`${this.horizonsMin[j]}min`]?.mae ?? null }
  lanes(i: number) { return Math.max(1, Math.min(4, Math.ceil((this.p95(i) * 0.25 * this.toVph) / LANE_SIZING_VPH))) }

  /** One illustrative junction per zone: the zone's four busiest detectors act as its N, S, E, W approaches. */
  junctions(): JunctionInfo[] {
    const net = this.a.network
    return net.zones.map((z) => {
      const s = [...z.sensors].sort((x, y) => net.sensors[y].p95 - net.sensors[x].p95).slice(0, 4)
      return { id: `Z${z.zone}`, name: `${zoneLabel(z.zone)} junction`, zone: zoneLabel(z.zone), approaches: s.map((id, k) => ({ label: 'NSEW'[k], sensor: String(id) })), assumed_four_way: true }
    })
  }
  private find(id?: string) { const js = this.junctions(); return js.find((j) => j.id === id) ?? js[0] }

  neighbours(inSet: number[], k = 6) {
    const net = this.a.network, S = new Set(inSet)
    const cx = inSet.reduce((a, i) => a + net.sensors[i].x, 0) / inSet.length, cy = inSet.reduce((a, i) => a + net.sensors[i].y, 0) / inSet.length
    const d2 = (i: number) => (net.sensors[i].x - cx) ** 2 + (net.sensors[i].y - cy) ** 2
    const cand = new Set<number>()
    for (const [u, v] of net.edges) { if (S.has(u) && !S.has(v)) cand.add(v); if (S.has(v) && !S.has(u)) cand.add(u) }
    let list = [...cand]
    if (!list.length) list = net.sensors.map((s) => s.id).filter((i) => !S.has(i))
    return list.sort((p, q) => d2(p) - d2(q)).slice(0, k)
  }

  whatif(junctionId: string | undefined, tIn: number, scenario: ScenarioId, intensity?: number, targetIn = 0, hIn = 1): WhatIf {
    const sc = SCENARIOS[scenario]
    const inten = intensity ?? sc.def
    const t = this.clampT(tIn)
    const h = Math.min(Math.max(hIn, 0), 3)
    const j = this.find(junctionId)
    const idx = j.approaches.map((a) => Number(a.sensor))
    const target = Math.min(Math.max(targetIn, 0), idx.length - 1)
    const share = 0.25
    const { tod, we } = this.feats(t)
    const ph = phasesOf(j.approaches.map((a) => a.label))
    const lanes = idx.map((i) => this.lanes(i))
    const sBase = lanes.map((l) => l * SAT)
    const lagsFor = (k: number, i: number) => {
      let L = this.lags(i, t)
      if (scenario === 'peak_hour') L = L.map((v, n) => v * (1 + (inten * n) / (LAGS - 1)))
      else if (scenario === 'density') L = L.map((v) => v * (1 + inten))
      else if (scenario === 'directional' && k === target) L = L.map((v) => v * (1 + inten))
      return L
    }
    const basePred = idx.map((i) => this.predict(this.lags(i, t), tod, we))
    const scnPred = idx.map((i, k) => this.predict(lagsFor(k, i), tod, we))
    const qBase = basePred.map((p) => p[h] * share * this.toVph)
    const qScn = scnPred.map((p) => p[h] * share * this.toVph)
    let sScn = [...sBase]
    let diverted = 0
    if (scenario === 'accident') { sScn = sScn.map((v, k) => (k === target ? v * (1 - inten) : v * 0.95)); diverted = qScn[target] * 0.3 * inten }
    else if (scenario === 'blockage') { sScn = sScn.map((v, k) => (k === target ? v * Math.max(1 - inten, 0.02) : v)); diverted = qScn[target] * 0.7 * inten }
    else if (scenario === 'capacity') sScn = sScn.map((v) => v * (1 - inten))
    sScn = sScn.map((v) => Math.max(v, 0.02 * SAT))
    if (diverted) qScn[target] -= diverted

    const before = planAndScore(qBase, sBase, lanes, ph)
    const keep = score(qScn, sScn, lanes, ph, before.adaptive.cycle_s, before.adaptive.green_s)
    const after = planAndScore(qScn, sScn, lanes, ph, undefined, 120, [before.adaptive.cycle_s, before.adaptive.green_s])

    const nb = this.neighbours(idx)
    const extra = diverted ? diverted : Math.max(qScn.reduce((a, b) => a + b, 0) - qBase.reduce((a, b) => a + b, 0), 0) * 0.5
    const perNb = extra / this.toVph / Math.max(nb.length, 1)
    const neighbours = nb.map((i) => {
      const f = this.predict(this.lags(i, t), tod, we)[h]
      return { sensor: String(i), zone: zoneLabel(this.a.network.sensors[i].zone), before_ratio: r1(f / this.p95(i), 3), after_ratio: r1((f + perNb) / this.p95(i), 3), before_flow: r1(f), after_flow: r1(f + perNb) }
    })
    const side = (res: ReturnType<typeof planAndScore>, q: number[], s: number[], pred: number[][], label: string): Side => ({
      label, demand_vph: q.map((v) => r1(v)), saturation_vph: s.map((v) => r1(v)),
      forecast_total: [0, 1, 2, 3].map((k) => r1(pred.reduce((a, p) => a + p[k] * share, 0) * this.toVph)),
      adaptive: pack(res.adaptive), fixed: pack(res.fixed), congestion_pct: r1(Math.min(res.adaptive.max_x, 2) * 100), travel_time_s: r1(travelTime(res.adaptive.delay_s)),
      y_phase: res.y_phase.map((v) => r1(v, 3)), curve: res.curve, webster_green_s: res.webster_green_s.map((v) => r1(v)), kept_incumbent: res.kept_incumbent,
    })
    const B = side(before, qBase, sBase, basePred, 'Current (forecast, no incident)')
    const A = side(after, qScn, sScn, scnPred, `After: ${sc.label}`)
    A.unchanged_plan = pack(keep)
    const improvement = keep.delay_s > 0 ? ((keep.delay_s - after.adaptive.delay_s) / keep.delay_s) * 100 : 0
    const vsFixed = after.fixed.delay_s > 0 ? ((after.fixed.delay_s - after.adaptive.delay_s) / after.fixed.delay_s) * 100 : 0
    const vehH = qScn.reduce((a, b) => a + b, 0) * 0.25
    return {
      junction: { id: j.id, zone: j.zone, approaches: j.approaches.map((a) => a.label), sensors: j.approaches.map((a) => a.sensor), lanes, assumed_four_way: true },
      time: this.time(t), t, horizon: `+${this.horizonsMin[h]} min`, horizons: this.horizonsMin.map((m) => `+${m} min`),
      scenario: { id: scenario, label: sc.label, intensity: inten, target: j.approaches[target].label, what: sc.what, kind: sc.kind },
      before: B, after: A,
      impact: {
        delay_change_pct: r1(((after.adaptive.delay_s - before.adaptive.delay_s) / Math.max(before.adaptive.delay_s, 1e-9)) * 100),
        queue_change_veh: r1(after.adaptive.queue_veh - before.adaptive.queue_veh), replan_saving_pct: r1(improvement), adaptive_vs_fixed_pct: r1(vsFixed),
        co2_saved_kg_15min: r1(((keep.delay_s - after.adaptive.delay_s) * vehH * CO2_G_PER_VEH_S) / 1000, 2), diverted_vph: r1(diverted),
      },
      neighbours,
      assumptions: {
        saturation_vph_per_lane: SAT, lost_time_s: LOST, queue_storage_m_per_veh: VEH_LEN_M, segment_m: SEGMENT_M, free_flow_kmh: FREE_KMH, co2_g_per_vehicle_second_idle: CO2_G_PER_VEH_S, analysis_period_h: T_AN,
        demand: 'forecast of the trained FedAvg model at the chosen horizon; one direction = a quarter of the detector flow', scenario: sc.what,
        neighbours: 'diverted (or half of the extra) traffic is spread evenly over the nearest connected sensors',
      },
      label: LABEL, provenance: 'benchmark', method: 'fedavg',
    }
  }

  explain(sensor: number, tIn: number, hIn = 2): Explain {
    const t = this.clampT(tIn), h = Math.min(Math.max(hIn, 0), 3)
    const L = this.lags(sensor, t)
    const { tod, we } = this.feats(t)
    const mu = this.m.norm[0], n = 3
    const f = (mask: boolean[]) => {
      const lg = new Array(LAGS).fill(mu)
      if (mask[0]) for (let k = LAGS - n; k < LAGS; k++) lg[k] = L[k]
      if (mask[1]) for (let k = 0; k < LAGS - n; k++) lg[k] = L[k]
      return this.predict(lg, mask[2] ? tod : 0.5, mask[3] ? we : 0)[h]
    }
    const phi = shapley(f, 4)
    const baseV = f([false, false, false, false])
    const pred = this.predict(L, tod, we), y = pred[h]
    const lagsOut = L.map((v, k) => {
      const L2 = [...L]; L2[k] += 1
      const g = this.predict(L2, tod, we)[h] - y
      return { lag_min: -(LAGS - k) * 5, flow: r1(v), gradient: r1(g, 4), attribution: r1(g * (v - mu), 2) }
    })
    const sweep = [0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.3].map((fc) => { const L3 = [...L]; for (let k = LAGS - n; k < LAGS; k++) L3[k] *= fc; return { factor: fc, forecast: r1(this.predict(L3, tod, we)[h]) } })
    const p95 = this.p95(sensor)
    const now = (L[9] + L[10] + L[11]) / 3, prev = (L[6] + L[7] + L[8]) / 3
    const trend = ((now - prev) / Math.max(prev, 1e-9)) * 100
    return explainPayload({ sensor: String(sensor), zone: zoneLabel(this.a.network.sensors[sensor].zone), time: this.time(t), t, horizonMin: this.horizonsMin[h], horizons: this.horizonsMin.map((m) => `+${m} min`), pred, y, baseV, phi, sal: lagsOut, sweep, p95, now, trend, ratio: y / p95, mae: this.mae(h), hour: tod * 24, weekend: !!we, unit: 'veh / 5 min' })
  }

  signalControl(tIn: number, hIn = 1, fixedCycle = 120): SignalControl {
    const t = this.clampT(tIn), h = Math.min(Math.max(hIn, 0), 3)
    const { tod, we } = this.feats(t)
    const rows = this.junctions().map((j) => {
      const idx = j.approaches.map((a) => Number(a.sensor))
      const ph = phasesOf(j.approaches.map((a) => a.label))
      const lanes = idx.map((i) => this.lanes(i)), s = lanes.map((l) => l * SAT)
      const now = idx.map((i) => { const L = this.lags(i, t); return ((L[9] + L[10] + L[11]) / 3) * 0.25 * this.toVph })
      const fc = idx.map((i) => this.predict(this.lags(i, t), tod, we)[h] * 0.25 * this.toVph)
      const res = planAndScore(fc, s, lanes, ph, undefined, fixedCycle)
      const xPh = [0, 1].map((p) => Math.max(0, ...res.adaptive.approaches.filter((_, k) => ph[k] === p).map((m) => m.x)))
      return {
        id: j.id, zone: j.zone, approaches: j.approaches.map((a) => a.label), lanes, now_vph: now.map((v) => r1(v)), forecast_vph: fc.map((v) => r1(v)),
        adaptive: pack(res.adaptive), fixed: pack(res.fixed), delay_saving_pct: r1(res.fixed.delay_s > 0 ? ((res.fixed.delay_s - res.adaptive.delay_s) / res.fixed.delay_s) * 100 : 0),
        priority_phase: xPh[0] >= xPh[1] ? 'N/S' : 'E/W', pressure: r1(Math.max(...xPh), 3), assumed_four_way: true, priority_rank: 0,
      }
    })
    rows.sort((p, q) => q.pressure - p.pressure)
    rows.forEach((r, k) => (r.priority_rank = k + 1))
    return { t, time: this.time(t), horizon: `+${this.horizonsMin[h]} min`, junctions: rows, mean_saving_pct: r1(rows.reduce((a, r) => a + r.delay_saving_pct, 0) / Math.max(rows.length, 1)), label: LABEL, provenance: 'benchmark', method: 'fedavg' }
  }
}

export const GROUPS = ['Last 15 min of flow', 'Flow 15-60 min ago', 'Time of day', 'Weekday / weekend']
export const band = (r: number) => (r < 0.55 ? 'Free flow' : r < 0.8 ? 'Moderate' : r < 0.95 ? 'Busy' : r < 1.05 ? 'Heavy' : 'Severe')

function explainPayload(o: { sensor: string; zone: string; time: string; t: number; horizonMin: number; horizons: string[]; pred: number[]; y: number; baseV: number; phi: number[]; sal: Explain['lags']; sweep: Explain['sensitivity']; p95: number; now: number; trend: number; ratio: number; mae: number | null; hour: number; weekend: boolean; unit: string }): Explain {
  const order = [0, 1, 2, 3].sort((p, q) => Math.abs(o.phi[q]) - Math.abs(o.phi[p]))
  const hh = Math.floor(o.hour) % 24, mm = Math.round((o.hour - Math.floor(o.hour)) * 60) % 60
  const peak = (o.hour >= 7 && o.hour < 11) || (o.hour >= 17 && o.hour < 21)
  const reasons = [
    `Predicted flow in ${o.horizonMin} min: ${o.y.toFixed(0)} ${o.unit}, ${(o.ratio * 100).toFixed(0)}% of this sensor's normal peak (${band(o.ratio)}).`,
    `Current level: ${o.now.toFixed(0)} ${o.unit} (${((o.now / Math.max(o.p95, 1e-9)) * 100).toFixed(0)}% of normal peak), ${o.trend > 3 ? 'rising' : o.trend < -3 ? 'falling' : 'steady'} (${o.trend >= 0 ? '+' : ''}${o.trend.toFixed(0)}% vs the 15 minutes before).`,
    `Time of day ${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')} is ${peak ? 'a usual peak period' : 'outside the usual peaks'}; ${o.weekend ? 'weekend' : 'weekday'} pattern.`,
    `Strongest driver: ${GROUPS[order[0]].toLowerCase()} (${o.phi[order[0]] >= 0 ? '+' : ''}${o.phi[order[0]].toFixed(1)} ${o.unit} vs the model's reference forecast of ${o.baseV.toFixed(0)}).`,
  ]
  if (o.mae != null) reasons.push(`Typical error of this model at +${o.horizonMin} min on held-out days: +/-${o.mae.toFixed(1)} ${o.unit} (MAE).`)
  return {
    sensor: o.sensor, zone: o.zone, time: o.time, t: o.t, horizon: `+${o.horizonMin} min`, horizons: o.horizons, unit: o.unit,
    forecast: o.pred.map((v) => r1(v)), prediction: r1(o.y, 2), reference_prediction: r1(o.baseV, 2), normal_peak: r1(o.p95), ratio: r1(o.ratio, 3), band: band(o.ratio),
    now: r1(o.now), trend_pct: r1(o.trend), mae: o.mae == null ? null : r1(o.mae, 2),
    factors: GROUPS.map((name, k) => ({ name, contribution: r1(o.phi[k], 2) })), lags: o.sal, sensitivity: o.sweep, reasons,
    method_note: 'Exact Shapley values over four input groups against a fixed reference input (all lags at the training mean, 12:00, weekday); contributions add up to prediction minus reference. Lag attribution = finite-difference gradient x (lag - mean).',
    label: "Explanation of the trained FedAvg model's own computation. It explains the model, not the cause of traffic.", provenance: 'benchmark', method: 'fedavg',
  }
}

export const DEFAULT_T = LAGS + STEPS_PER_DAY * 3 + 8 * 12 + 6 // Monday 08:30 of the held-out test period
