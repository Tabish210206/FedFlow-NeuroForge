import { useEffect, useMemo, useState } from 'react'
import { Brain, Gauge as GaugeIcon, Layers, Lightbulb, Loader2, Sparkles, TrafficCone } from 'lucide-react'
import type { Explain, JunctionInfo, WhatIf } from '../engine/insights'
import { forecastAt } from '../engine/forecast'
import { api } from '../pilot/api'
import * as S from '../engine/sources'
import { ratioColor } from '../components/IsoTwin'
import { Bars, Contributions, LineArea } from '../components/charts'
import { SourceBar, SourceGate, useSource } from '../components/SourceBar'
import { Badge, Honest, PageHeader, Panel, Segmented, ZONE_COLORS } from '../ui'
import { useApp } from '../state'

type ZoneRow = { name: string; now: number; fut: number }

export default function Explainability({ query }: { query: URLSearchParams }) {
  const { pems, a } = useApp()
  const [ctx, setSource] = useSource(query.get('src'))
  const [sensor, setSensor] = useState(query.get('s') || '')
  const [h, setH] = useState(2)
  const [ex, setEx] = useState<Explain | null>(null)
  const [plan, setPlan] = useState<WhatIf | null>(null)
  const [zones, setZones] = useState<ZoneRow[]>([])
  const [err, setErr] = useState<string | null>(null)
  const key = S.sourceKey(ctx.src)

  const sensors = useMemo(() => {
    if (ctx.src.kind === 'pems') return a.network.sensors.map((s) => ({ id: String(s.id), label: `Sensor ${s.id} · Zone ${String.fromCharCode(65 + s.zone)}`, p95: s.p95 }))
    return (ctx.summary?.sensor_table ?? []).map((s) => ({ id: s.id, label: `${s.id} · ${ctx.summary?.zones[s.zone]?.name ?? s.zone}`, p95: s.p95 }))
  }, [ctx.src.kind, ctx.summary, a])
  useEffect(() => {
    if (!ctx.ready || !sensors.length) return
    if (!sensors.find((s) => s.id === sensor)) setSensor(ctx.src.kind === 'pems' ? String([...a.network.sensors].sort((p, q) => q.p95 - p.p95)[0].id) : sensors[0].id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ctx.ready, sensors])

  useEffect(() => {
    if (!ctx.ready || !sensor || !sensors.find((s) => s.id === sensor)) return
    let live = true
    setErr(null)
    const run = async () => {
      const e = await S.explain(ctx.src, pems, { sensor, t: ctx.t, h })
      const js: JunctionInfo[] = await S.junctions(ctx.src, pems)
      const j = ctx.src.kind === 'pems' ? js.find((x) => x.id === `Z${a.network.sensors[Number(sensor)].zone}`) : js.find((x) => x.approaches.some((p) => p.sensor === sensor)) ?? js[0]
      const p = j ? await S.whatif(ctx.src, pems, { junction: j.id, t: ctx.t, scenario: 'density', intensity: 0, h: 1 }) : null
      let z: ZoneRow[] = []
      if (ctx.src.kind === 'pems') {
        const t = ctx.t
        z = a.network.zones.map((zz) => ({
          name: `Zone ${String.fromCharCode(65 + zz.zone)}`,
          now: zz.sensors.reduce((acc, id) => acc + a.test.rows[id][t - 1] / a.network.sensors[id].p95, 0) / zz.sensors.length,
          fut: zz.sensors.reduce((acc, id) => acc + (forecastAt(pems.m, a.test, id, t)?.[h] ?? 0) / a.network.sensors[id].p95, 0) / zz.sensors.length,
        }))
      } else {
        const tw = await api<{ nodes: { zone: number; index_now: number | null; index_h: number[] }[] }>(`/cities/${ctx.src.city}/twin?t=${ctx.t}`)
        z = (ctx.summary?.zones ?? []).map((zz) => {
          const n = tw.nodes.filter((x) => x.zone === zz.zone)
          return { name: zz.name, now: n.reduce((acc, x) => acc + (x.index_now ?? 0), 0) / Math.max(n.length, 1), fut: n.reduce((acc, x) => acc + x.index_h[h], 0) / Math.max(n.length, 1) }
        })
      }
      if (live) { setEx(e); setPlan(p); setZones(z) }
    }
    run().catch((e) => live && setErr(String(e.message ?? e)))
    return () => { live = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ctx.ready, sensor, ctx.t, h, key])

  // vehicle density analysis (PeMS only: measured occupancy and speed)
  const dens = useMemo(() => {
    if (ctx.src.kind !== 'pems' || !a.extra || !sensor) return null
    const i = Number(sensor), t = ctx.t
    const ks = Array.from({ length: 36 }, (_, k) => t - 36 + k).filter((k) => k >= 0)
    const flow = ks.map((k) => a.test.rows[i][k] * 12)
    const spd = ks.map((k) => a.extra!.speed[i][k] * 1.609)
    const occ = ks.map((k) => a.extra!.occ[i][k] * 100)
    const den = ks.map((_, n) => (spd[n] > 1 ? flow[n] / spd[n] : 0))
    return { labels: ks.map((k) => ctx.timeLabel(k + 1).split(' · ')[1] ?? ''), flow, spd, occ, den }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ctx.src.kind, a, sensor, ctx.t])

  return (
    <div className="space-y-4">
      <PageHeader kicker={<><Sparkles size={13} /> AI explainability</>} title="Why does the AI predict congestion here?"
        sub="Every number on this page is computed from the trained federated model itself: exact Shapley values over its inputs, per-minute attributions, a sensitivity test and the signal optimiser's own delay curve."
        right={<Badge tone="violet">Explains the model, not the cause of traffic</Badge>} />
      <SourceBar ctx={ctx} onChange={setSource}>
        {ctx.ready && (
          <>
            <select value={sensor} onChange={(e) => setSensor(e.target.value)} aria-label="Sensor" className="max-w-[240px]">{sensors.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}</select>
            <Segmented<number> value={h} onChange={setH} options={(ex?.horizons ?? ['+5 min', '+15 min', '+30 min', '+60 min']).map((l, i) => ({ value: i, label: l }))} />
          </>
        )}
      </SourceBar>
      <SourceGate ctx={ctx}>
        {err && <div className="card p-4 text-[13px] text-rose-300">{err}</div>}
        {!ex ? <div className="card flex h-60 items-center justify-center gap-2 text-ink-400"><Loader2 className="animate-spin" size={18} /> Explaining…</div> : (
          <div className="space-y-4">
            <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)_minmax(0,1fr)]">
              <Panel title="Prediction" icon={<Brain size={14} />} sub={`${ex.zone} · sensor ${ex.sensor} · ${ex.time}`}>
                <div className="flex items-end justify-between">
                  <div><div className="label">Forecast {ex.horizon}</div><div className="num kpi-glow text-[40px] font-semibold leading-none" style={{ color: ratioColor(ex.ratio) }}>{ex.prediction.toFixed(0)}</div><div className="text-[11.5px] text-ink-400">{ex.unit}{ex.mae != null && <> · typical error ±{ex.mae.toFixed(1)}</>}</div></div>
                  <div className="text-right"><div className="label">vs normal peak</div><div className="num text-[26px] font-semibold" style={{ color: ratioColor(ex.ratio) }}>{(ex.ratio * 100).toFixed(0)}%</div><Badge tone={ex.ratio >= 1.05 ? 'bad' : ex.ratio >= 0.95 ? 'warn' : 'good'}>{ex.band}</Badge></div>
                </div>
                <div className="mt-3 grid grid-cols-4 gap-1.5">
                  {ex.forecast.map((v, i) => <div key={i} className={`rounded-lg p-1.5 text-center ring-1 ${i === h ? 'bg-cyan-400/10 ring-cyan-300/30' : 'bg-white/[0.03] ring-white/5'}`}><div className="text-[10px] text-ink-400">{ex.horizons[i]}</div><div className="num text-[13px] font-semibold text-white">{v.toFixed(0)}</div></div>)}
                </div>
                <div className="mt-3 text-[11.5px] text-ink-400">Normal peak (95th percentile in training): <b className="num text-ink-200">{ex.normal_peak.toFixed(0)}</b> · now <b className="num text-ink-200">{ex.now.toFixed(0)}</b> · trend <b className={`num ${ex.trend_pct > 0 ? 'text-amber-300' : 'text-cyan-300'}`}>{ex.trend_pct >= 0 ? '+' : ''}{ex.trend_pct.toFixed(0)}%</b></div>
              </Panel>
              <Panel title="What drives this prediction" icon={<Layers size={14} />} sub={`Shapley contributions · reference forecast ${ex.reference_prediction.toFixed(0)} → prediction ${ex.prediction.toFixed(0)}`}>
                <Waterfall ex={ex} />
                <div className="mt-3"><Contributions items={ex.factors.map((f) => ({ name: f.name, value: f.contribution }))} unit={ex.unit} /></div>
              </Panel>
              <Panel title="In plain words" icon={<Lightbulb size={14} />} sub="Generated from the numbers on this page">
                <ol className="space-y-2">
                  {ex.reasons.map((r, i) => <li key={i} className="flex gap-2 text-[12.5px] leading-snug text-ink-200"><span className="num mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-cyan-400/15 text-[10.5px] text-cyan-200">{i + 1}</span>{r}</li>)}
                </ol>
              </Panel>
            </div>

            <div className="grid gap-4 xl:grid-cols-3">
              <Panel title="Which minutes matter" sub="Attribution of each of the last 12 readings: model gradient × (reading − average). Recent readings usually dominate.">
                <Bars groups={ex.lags.map((l) => `${l.lag_min}′`)} height={150} series={[{ name: 'Attribution (abs)', color: '#a78bfa', values: ex.lags.map((l) => Math.abs(l.attribution)) }]} />
                <div className="mt-2"><LineArea labels={ex.lags.map((l) => `${l.lag_min}′`)} height={90} series={[{ name: `Input flow (${ex.unit})`, color: '#22d3ee', values: ex.lags.map((l) => l.flow), area: true }]} /></div>
              </Panel>
              <Panel title="Sensitivity test" sub="If the last 15 minutes had been lower or higher, what would the model predict?">
                <LineArea labels={ex.sensitivity.map((s) => `${Math.round((s.factor - 1) * 100) >= 0 ? '+' : ''}${Math.round((s.factor - 1) * 100)}%`)} height={170} marker={3} series={[{ name: `Forecast ${ex.horizon}`, color: '#f59e0b', values: ex.sensitivity.map((s) => s.forecast), area: true }, { name: 'Normal peak', color: '#f87171', values: ex.sensitivity.map(() => ex.normal_peak), dashed: true }]} />
                <div className="mt-1 text-[11.5px] text-ink-400">Slope: +10% recent traffic → <b className="num text-ink-200">{(ex.sensitivity[4].forecast - ex.sensitivity[3].forecast >= 0 ? '+' : '')}{(ex.sensitivity[4].forecast - ex.sensitivity[3].forecast).toFixed(1)}</b> {ex.unit} in the forecast.</div>
              </Panel>
              <Panel title="Zone-wise congestion" sub={`Average load vs normal peak · now and at ${ex.horizon}`}>
                <div className="space-y-2">
                  {zones.map((z, k) => (
                    <div key={z.name} className="grid grid-cols-[78px_1fr_72px] items-center gap-2 text-[12px]">
                      <span className="flex items-center gap-1.5 truncate text-ink-300"><span className="h-2 w-2 shrink-0 rounded-full" style={{ background: ZONE_COLORS[k % 8] }} />{z.name}</span>
                      <div className="relative h-2.5 rounded bg-white/5">
                        <div className="absolute inset-y-0 left-0 rounded" style={{ width: `${Math.min(100, z.fut * 85)}%`, background: ratioColor(z.fut), opacity: 0.4 }} />
                        <div className="absolute inset-y-0 left-0 rounded" style={{ width: `${Math.min(100, z.now * 85)}%`, background: ratioColor(z.now) }} />
                      </div>
                      <span className="num text-right text-ink-300">{Math.round(z.now * 100)}→{Math.round(z.fut * 100)}%</span>
                    </div>
                  ))}
                </div>
              </Panel>
            </div>

            <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
              <Panel title="Vehicle density analysis" icon={<GaugeIcon size={14} />} sub={dens ? 'Measured by the loop detector: speed and occupancy; density = flow / speed (veh/km, all lanes)' : 'Needs speed or occupancy columns'}>
                {dens ? (
                  <>
                    <LineArea labels={dens.labels} height={140} xTicks={6} series={[{ name: 'Density (veh/km)', color: '#fb923c', values: dens.den, area: true }, { name: 'Occupancy (%)', color: '#22d3ee', values: dens.occ }]} />
                    <div className="mt-2"><LineArea labels={dens.labels} height={100} xTicks={6} unit=" km/h" series={[{ name: 'Speed (km/h)', color: '#34d399', values: dens.spd, area: true }]} /></div>
                  </>
                ) : <p className="text-[12.5px] text-ink-400">This dataset has flow counts only. Add a <code>speed</code> column to the CSV to see density here; the forecasting itself only uses flow.</p>}
              </Panel>
              {plan && (
                <Panel title="Signal decision reasoning" icon={<TrafficCone size={14} />} sub={`${plan.junction.id} · why this cycle and this green split`}>
                  <div className="grid gap-3 sm:grid-cols-3">
                    <div className="rounded-lg bg-white/[0.03] p-2.5 ring-1 ring-white/5"><div className="label">Critical flow ratio</div><div className="num mt-1 text-[14px] text-white">N/S {plan.before.y_phase[0].toFixed(2)} · E/W {plan.before.y_phase[1].toFixed(2)}</div><div className="text-[10.5px] text-ink-400">busiest approach demand ÷ saturation flow, per phase</div></div>
                    <div className="rounded-lg bg-white/[0.03] p-2.5 ring-1 ring-white/5"><div className="label">Green split</div><div className="num mt-1 text-[14px] text-white">{plan.before.adaptive.green_s[0]} s · {plan.before.adaptive.green_s[1]} s</div><div className="text-[10.5px] text-ink-400">Webster start {plan.before.webster_green_s[0]} · {plan.before.webster_green_s[1]} s, refined to minimise delay</div></div>
                    <div className="rounded-lg bg-white/[0.03] p-2.5 ring-1 ring-white/5"><div className="label">Cycle</div><div className="num mt-1 text-[14px] text-white">{plan.before.adaptive.cycle_s} s → {plan.before.adaptive.delay_s.toFixed(1)} s/veh</div><div className="text-[10.5px] text-ink-400">lowest point of the delay curve below</div></div>
                  </div>
                  <div className="mt-3">
                    <LineArea labels={plan.before.curve.map((c) => `${c.cycle_s}s`)} height={150} unit=" s/veh" marker={plan.before.curve.findIndex((c) => c.cycle_s === plan.before.adaptive.cycle_s)} series={[{ name: 'Predicted average delay for each cycle length', color: '#22d3ee', values: plan.before.curve.map((c) => Math.min(c.delay_s, 300)), area: true }]} />
                  </div>
                  <p className="mt-2 text-[12px] leading-snug text-ink-300">
                    {plan.before.y_phase[0] >= plan.before.y_phase[1] ? 'North/South' : 'East/West'} gets the longer green because its busiest approach uses a larger share of its capacity ({Math.max(...plan.before.y_phase).toFixed(2)} vs {Math.min(...plan.before.y_phase).toFixed(2)}). Shorter cycles waste less time when demand is light; longer cycles add capacity when it is heavy. The optimiser picks the cycle where the predicted delay is lowest, here {plan.before.adaptive.cycle_s} s, versus {plan.before.fixed.delay_s.toFixed(1)} s/veh for a fixed 120 s plan.
                  </p>
                </Panel>
              )}
            </div>
            <Honest>{ex.method_note} {ex.label}</Honest>
          </div>
        )}
      </SourceGate>
    </div>
  )
}

function Waterfall({ ex }: { ex: Explain }) {
  const steps = [{ name: 'Reference', v: ex.reference_prediction, base: 0, total: true }]
  let run = ex.reference_prediction
  for (const f of ex.factors) { steps.push({ name: f.name.replace(' of flow', '').replace('Weekday / weekend', 'Day type'), v: f.contribution, base: run, total: false }); run += f.contribution }
  steps.push({ name: 'Prediction', v: ex.prediction, base: 0, total: true })
  const vals = steps.flatMap((s) => (s.total ? [0, s.v] : [s.base, s.base + s.v]))
  const lo = Math.min(0, ...vals), hi = Math.max(...vals) * 1.08 || 1
  const W = 560, H = 150, B = 22, bw = W / steps.length
  const Y = (v: number) => 8 + (1 - (v - lo) / (hi - lo)) * (H - 8 - B)
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ height: H }}>
      {steps.map((s, i) => {
        const y0 = s.total ? 0 : s.base, y1 = s.total ? s.v : s.base + s.v
        const c = s.total ? '#22d3ee' : s.v >= 0 ? '#f87171' : '#34d399'
        return (
          <g key={i}>
            <rect x={i * bw + bw * 0.18} width={bw * 0.64} y={Y(Math.max(y0, y1))} height={Math.max(1.5, Math.abs(Y(y0) - Y(y1)))} rx="3" fill={c} opacity={s.total ? 0.9 : 0.8} />
            <text x={i * bw + bw / 2} y={Y(Math.max(y0, y1)) - 4} textAnchor="middle" fontSize="10.5" fill="#e2e8f0" fontFamily="JetBrains Mono, monospace">{s.total ? s.v.toFixed(0) : `${s.v >= 0 ? '+' : ''}${s.v.toFixed(1)}`}</text>
            <text x={i * bw + bw / 2} y={H - 6} textAnchor="middle" fontSize="10" fill="#94a3b8">{s.name.length > 14 ? `${s.name.slice(0, 13)}…` : s.name}</text>
          </g>
        )
      })}
    </svg>
  )
}
