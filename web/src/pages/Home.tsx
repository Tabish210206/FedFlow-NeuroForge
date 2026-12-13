import { useEffect, useMemo, useState } from 'react'
import { Activity, AlertTriangle, ArrowRight, BrainCircuit, Car, Cpu, Gauge as GaugeIcon, Leaf, Lock, Pause, Play, Radio, SkipForward, Sparkles, TrafficCone, Wand2, Zap } from 'lucide-react'
import { HORIZON_LABELS, LAGS, stepLabel, type Results } from '../engine/data'
import { forecastAt } from '../engine/forecast'
import { CO2_G_PER_VEH_S, SCENARIOS, type JunctionInfo, type PemsInsights, type ScenarioId, type SignalRow, type WhatIf } from '../engine/insights'
import IsoTwin, { ratioColor, type PhaseState, type TwinApproach } from '../components/IsoTwin'
import { Bars, Contributions, Gauge, LineArea, PhaseBar, Spark } from '../components/charts'
import { NetworkMap, type NodeValue } from '../components/NetworkMap'
import { Badge, Honest, KpiTile, LiveDot, Panel, Segmented, ZONE_COLORS, congestionLabel, losColor, losOf, zoneName } from '../ui'
import { go, useApp } from '../state'

// tiny external store so the 4 Hz signal ticker does not re-render the whole page
const phaseStore = { v: null as PhaseState | null, subs: new Set<() => void>(), set(p: PhaseState) { this.v = p; this.subs.forEach((f) => f()) } }
function usePhase() {
  const [, force] = useState(0)
  useEffect(() => { const f = () => force((n) => n + 1); phaseStore.subs.add(f); return () => { phaseStore.subs.delete(f) } }, [])
  return phaseStore.v
}

export default function Home() {
  const { a, pems, t, setT, playing, setPlaying, junction, setJunction, settings } = useApp()
  const { network: net, test, results } = a
  const [mode, setMode] = useState<'adaptive' | 'fixed'>('adaptive')
  const sc = useMemo(() => pems.signalControl(t, 1), [pems, t])
  const js = useMemo(() => pems.junctions(), [pems])
  const J = js.find((j) => j.id === junction) ?? js[0]
  const row = sc.junctions.find((r) => r.id === J.id)!
  const zone = Number(J.id.slice(1))
  const ids = J.approaches.map((x) => Number(x.sensor))

  // forecasts for all sensors at t (FedAvg GRU)
  const fc = useMemo(() => net.sensors.map((s) => forecastAt(pems.m, test, s.id, t)), [net, pems, test, t])
  const nowRatio = net.sensors.map((s) => test.rows[s.id][t - 1] / s.p95)
  const values: (NodeValue | null)[] = net.sensors.map((s, i) => ({ flow: test.rows[s.id][t - 1], ratio: nowRatio[i], forecast: fc[i]?.[2] }))
  const heavy = nowRatio.filter((r) => r >= 0.95).length
  const cityVph = net.sensors.reduce((acc, s) => acc + test.rows[s.id][t - 1], 0) * 12
  const junctionVph = row.now_vph.reduce((x, y) => x + y, 0)
  const speedAt = (i: number, k: number) => (a.extra ? a.extra.speed[i][k] * 1.609 : NaN)
  const citySpeed = a.extra ? net.sensors.reduce((acc, s) => acc + speedAt(s.id, t - 1), 0) / net.sensors.length : NaN
  const jSpeed = a.extra ? ids.reduce((acc, i) => acc + speedAt(i, t - 1), 0) / ids.length : NaN
  const hist = useMemo(() => Array.from({ length: 24 }, (_, k) => t - 24 + k).filter((k) => k >= 1).map((k) => ({
    vol: ids.reduce((acc, i) => acc + test.rows[i][k], 0) * 3,
    spd: a.extra ? net.sensors.reduce((acc, s) => acc + a.extra!.speed[s.id][k] * 1.609, 0) / net.sensors.length : 0,
    cong: net.sensors.filter((s) => test.rows[s.id][k] / s.p95 >= 0.95).length / net.sensors.length * 100,
  })), [net, test, a.extra, t, ids.join()])
  // CO2 estimate: (fixed - adaptive) delay x vehicles per hour x idling emission, over the 8 junctions
  const co2 = sc.junctions.reduce((acc, r) => acc + Math.max(0, r.fixed.delay_s - r.adaptive.delay_s) * r.forecast_vph.reduce((x, y) => x + y, 0) * CO2_G_PER_VEH_S, 0) / 1000

  const approaches: TwinApproach[] = J.approaches.map((ap, k) => ({
    label: ap.label as TwinApproach['label'], vph: row.now_vph[k], ratio: row.forecast_vph[k] / (net.sensors[ids[k]].p95 * 3),
    tag: `→ ${Math.round(row.forecast_vph[k])} veh/h in 15 min`,
  }))
  const plan = mode === 'adaptive' ? { cycle: row.adaptive.cycle_s, green: [row.adaptive.green_s[0], row.adaptive.green_s[1]] as [number, number] } : { cycle: 120, green: [55, 55] as [number, number] }
  const india = settings.vehicleMix === 'india'
  const leftHand = settings.drive === 'left'

  const alerts = net.sensors.map((s, i) => ({ s, now: nowRatio[i], f30: fc[i] ? fc[i]![2] / s.p95 : 0 })).filter((x) => x.f30 >= 0.95 && x.now < x.f30).sort((p, q) => q.f30 - p.f30).slice(0, 5)
  const los = losOf(row.adaptive.delay_s)

  // junction analytics: last 2 h observed + next hour forecast (sum of the four approach detectors, one direction each)
  const jSeries = useMemo(() => {
    const past = Array.from({ length: 24 }, (_, k) => t - 24 + k)
    const obs = past.map((k) => ids.reduce((acc, i) => acc + test.rows[i][k], 0) * 3)
    const f = ids.map((i) => forecastAt(pems.m, test, i, t))
    const fut = [1, 3, 6, 12].map((_, hIdx) => f.reduce((acc, v) => acc + (v ? v[hIdx] : 0), 0) * 3)
    const labels = [...past.map((k) => stepLabel(test.t0 + k, false)), ...[1, 3, 6, 12].map((h) => stepLabel(test.t0 + t + h - 1, false))]
    const observed: (number | null)[] = [...obs, null, null, null, null]
    const forecast: (number | null)[] = [...past.map((_, k) => (k === 23 ? obs[23] : null)), ...fut]
    const actual: (number | null)[] = [...past.map(() => null), ...[1, 3, 6, 12].map((h) => ids.reduce((acc, i) => acc + test.rows[i][t + h - 1], 0) * 3)]
    return { labels, observed, forecast, actual }
  }, [ids, test, t, pems])

  const twinH = 724
  return (
    <div className="page-in space-y-4">
      {/* ---------------------------------------------------------------- header strip */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="hud-title flex items-center gap-2"><LiveDot color="#22d3ee" /> NeuroForge · FedFlow smart traffic command centre</div>
          <h1 className="mt-1 font-[family-name:var(--font-display)] text-[26px] font-semibold tracking-tight text-white">
            {J.name} <span className="text-ink-400">·</span> <span className="num text-[20px] text-cyan-300">{stepLabel(test.t0 + t)}</span>
          </h1>
          <p className="text-[12.5px] text-ink-400">Replay of 12 held-out days from 170 real loop detectors (PeMS08). Forecasts by the federated GRU; signal plans recomputed every 5 minutes.</p>
        </div>
        <div className="glass flex flex-wrap items-center gap-2 p-2">
          <select value={J.id} onChange={(e) => setJunction(e.target.value)} aria-label="Junction">
            {js.map((j) => <option key={j.id} value={j.id}>{j.name}</option>)}
          </select>
          <Segmented<'adaptive' | 'fixed'> value={mode} onChange={setMode} options={[{ value: 'adaptive', label: 'Adaptive AI' }, { value: 'fixed', label: 'Fixed 120 s' }]} />
          <button onClick={() => setPlaying(!playing)} className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-400/15 px-3 py-1.5 text-[12.5px] font-semibold text-cyan-200 ring-1 ring-cyan-300/30 hover:bg-cyan-400/25">
            {playing ? <Pause size={14} /> : <Play size={14} />}{playing ? 'Pause' : 'Replay'}
          </button>
          <button onClick={() => setT((v) => Math.min(pems.maxT, v + 12))} className="inline-flex items-center gap-1 rounded-lg bg-white/5 px-2.5 py-1.5 text-[12.5px] text-ink-200 ring-1 ring-white/10 hover:bg-white/10"><SkipForward size={14} />+1 h</button>
        </div>
      </div>

      {/* ---------------------------------------------------------------- KPI strip */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <KpiTile label="Traffic volume" value={Math.round(junctionVph).toLocaleString()} unit="veh/h · junction" icon={<Car size={15} />} sub={<>all 170 detectors: <b className="num text-ink-200">{Math.round(cityVph / 1000)}k</b> veh/h counted</>}>
          <Spark values={hist.map((h) => h.vol)} />
        </KpiTile>
        <KpiTile label="Average speed" value={isFinite(citySpeed) ? citySpeed.toFixed(0) : '–'} unit="km/h · measured" color="#34d399" icon={<GaugeIcon size={15} />} sub={<>junction detectors <b className="num text-ink-200">{isFinite(jSpeed) ? jSpeed.toFixed(0) : '–'}</b> km/h (PeMS freeway loops)</>}>
          <Spark values={hist.map((h) => h.spd)} color="#34d399" />
        </KpiTile>
        <KpiTile label="Congestion" value={((heavy / net.sensors.length) * 100).toFixed(0)} unit="% of sensors ≥ normal peak" color={heavy / net.sensors.length > 0.15 ? '#fb923c' : '#facc15'} icon={<Activity size={15} />} sub={`${heavy} of ${net.sensors.length} detectors heavy or severe`}>
          <Spark values={hist.map((h) => h.cong)} color="#fb923c" />
        </KpiTile>
        <KpiTile label="CO₂ avoided (est.)" value={co2.toFixed(0)} unit="kg / h · 8 junctions" color="#a3e635" icon={<Leaf size={15} />} sub="adaptive vs fixed 120 s, idling 0.65 g per vehicle-second">
          <Spark values={sc.junctions.map((r) => Math.max(0, r.fixed.delay_s - r.adaptive.delay_s))} color="#a3e635" />
        </KpiTile>
        <KpiTile label="IoT sensor network" value={net.sensors.filter((s) => isFinite(test.rows[s.id][t - 1])).length} unit={`/ ${net.sensors.length} online`} color="#22d3ee" icon={<Radio size={15} />} sub="loop detectors · flow, occupancy, speed · 8 zone servers">
          <div className="flex h-[34px] items-end gap-1">{net.zones.map((z) => <div key={z.zone} title={`${zoneName(z.zone)}: ${z.sensors.length} sensors`} className="flex-1 rounded-t" style={{ height: `${20 + (z.sensors.length / 48) * 80}%`, background: ZONE_COLORS[z.zone], opacity: 0.85 }} />)}</div>
        </KpiTile>
      </div>

      {/* ---------------------------------------------------------------- main deck */}
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
        <div className="card neon-edge scanline relative overflow-hidden p-0">
          <IsoTwin key={`${J.id}-${leftHand}-${india}`} approaches={approaches} plan={plan} height={twinH} leftHand={leftHand} india={india} speed={settings.twinSpeed} seed={zone + 3} onPhase={(p) => phaseStore.set(p)}>
            <div className="glass absolute left-3 top-3 px-3 py-2">
              <div className="hud-title">Digital twin · {J.id}</div>
              <div className="mt-0.5 text-[12px] text-ink-200">{J.zone} · detectors {ids.join(', ')}</div>
              <div className="mt-1 flex items-center gap-2 text-[11px] text-ink-400"><LiveDot /> {mode === 'adaptive' ? 'Adaptive AI plan active' : 'Fixed-time plan active'} · {settings.drive === 'left' ? 'left-hand traffic' : 'right-hand traffic'}</div>
            </div>
            <div className="glass absolute right-3 top-3 px-3 py-2 text-[11px]">
              <div className="hud-title mb-1">Flow paths</div>
              {[['Free flow', 0.4], ['Busy', 0.9], ['Heavy', 1.0], ['Severe', 1.2]].map(([n, r]) => <div key={n as string} className="flex items-center gap-1.5 text-ink-300"><span className="h-1.5 w-4 rounded" style={{ background: ratioColor(r as number) }} />{n as string}</div>)}
            </div>
            <div className="glass absolute bottom-3 left-3 right-3 flex items-center gap-3 px-3 py-2">
              <span className="num w-40 shrink-0 whitespace-nowrap text-[12px] text-cyan-200">{stepLabel(test.t0 + t)}</span>
              <input type="range" min={LAGS} max={pems.maxT} value={t} onChange={(e) => setT(Number(e.target.value))} aria-label="Replay time" />
              <span className="hidden shrink-0 text-[11px] text-ink-400 lg:inline">vehicles: simulated arrivals at the measured rate</span>
            </div>
          </IsoTwin>
        </div>

        <div className="grid content-start gap-3">
          <SignalLive row={row} mode={mode} />
          <Panel title="City traffic map" icon={<Zap size={14} />} sub="170 sensors, colour = flow vs normal peak. Glow = this junction's zone." right={<Badge tone={heavy > 20 ? 'warn' : 'good'}>{heavy} heavy</Badge>}>
            <NetworkMap net={net} values={values} highlightZone={zone} height={210} />
          </Panel>
        </div>
      </div>

      {/* ---------------------------------------------------------------- bottom deck: FL · what-if · XAI */}
      <div className="grid gap-4 lg:grid-cols-3">
        <FlProgress results={results} />
        <QuickWhatIf pems={pems} J={J} t={t} />
        <QuickExplain pems={pems} t={t} sensor={ids[row.forecast_vph.indexOf(Math.max(...row.forecast_vph))]} />
      </div>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)_minmax(0,1fr)]">
        <Panel title="Traffic data analytics" icon={<Activity size={14} />} sub="Junction demand, one direction per detector (veh/h). Observed for the last 2 h, then the federated forecast and what actually happened.">
          <LineArea labels={jSeries.labels} marker={23} unit=" veh/h" height={170} series={[
            { name: 'Observed', color: '#22d3ee', values: jSeries.observed, area: true },
            { name: 'Forecast (FedAvg GRU)', color: '#a78bfa', values: jSeries.forecast, dashed: true },
            { name: 'Actual (held out)', color: '#34d399', values: jSeries.actual, width: 1.5 },
          ]} />
          <div className="mt-3">
            <Bars groups={J.approaches.map((x) => `${x.label} · S${x.sensor}`)} unit=" veh/h" height={120} series={[
              { name: 'Now', color: '#22d3ee', values: row.now_vph },
              { name: 'Forecast +15 min', color: '#a78bfa', values: row.forecast_vph },
            ]} />
          </div>
        </Panel>
        <Panel title="Intersection performance" icon={<GaugeIcon size={14} />} sub="HCM 2000 level of service from the predicted control delay of the active adaptive plan.">
          <Gauge value={row.adaptive.delay_s} max={90} color={losColor(los)} label={`LOS ${los}`} sub={<><b className="num text-ink-200">{row.adaptive.delay_s.toFixed(1)} s</b> per vehicle · fixed plan {row.fixed.delay_s.toFixed(1)} s</>} />
          <div className="mt-3 grid grid-cols-3 gap-2 text-center">
            {[['Saving', `${row.delay_saving_pct.toFixed(0)}%`, '#34d399'], ['Queue', `${row.adaptive.queue_veh.toFixed(0)} veh`, '#22d3ee'], ['Pressure', `x=${row.pressure.toFixed(2)}`, row.pressure > 0.95 ? '#f87171' : '#facc15']].map(([k, v, c]) => (
              <div key={k} className="rounded-lg bg-white/[0.03] p-2 ring-1 ring-white/5"><div className="label">{k}</div><div className="num mt-0.5 text-[14px] font-semibold" style={{ color: c }}>{v}</div></div>
            ))}
          </div>
          <div className="mt-2 text-[10.5px] text-ink-400">LOS A ≤10 s · B ≤20 · C ≤35 · D ≤55 · E ≤80 · F &gt;80 s/veh</div>
        </Panel>
        <Panel title="Early warnings" icon={<AlertTriangle size={14} />} sub="Not jammed now, predicted above normal peak in 30 min (anomaly feed).">
          {alerts.length === 0 && <p className="text-[12.5px] text-ink-400">No congestion expected in the next 30 minutes.</p>}
          <ul className="space-y-1.5">
            {alerts.map((x) => (
              <li key={x.s.id} className="flex items-center justify-between rounded-lg bg-white/[0.03] px-2.5 py-1.5 ring-1 ring-white/5">
                <div className="text-[12px]"><span className="text-white">Sensor {x.s.id}</span> <span className="text-ink-400">· {zoneName(x.s.zone)}</span>
                  <div className="text-[11px] text-ink-400">{Math.round(x.now * 100)}% → <span style={{ color: ratioColor(x.f30) }}>{Math.round(x.f30 * 100)}% of peak</span></div></div>
                <Badge tone={x.f30 >= 1.05 ? 'bad' : 'warn'}>{congestionLabel(x.f30)}</Badge>
              </li>
            ))}
          </ul>
        </Panel>
      </div>
      <HomeFooterNote />
    </div>
  )
}

function SignalLive({ row, mode }: { row: SignalRow; mode: 'adaptive' | 'fixed' }) {
    const ph = usePhase()
    const p = mode === 'adaptive' ? row.adaptive : row.fixed
    const active = ph?.phase ?? 0, state = ph?.state ?? 'green'
    const col = state === 'green' ? '#22c55e' : state === 'amber' ? '#f59e0b' : '#ef4444'
    return (
      <Panel title="Adaptive signal control" icon={<TrafficCone size={14} />} right={<Badge tone="warn">SIMULATED</Badge>} sub={`Plan from the +15 min forecast · HCM 2000 delay`}>
        <div className="grid grid-cols-3 gap-2">
          <div className="rounded-xl bg-white/[0.03] p-2.5 ring-1 ring-white/5"><div className="label">Cycle</div><div className="num mt-1 text-[22px] font-semibold text-white">{p.cycle_s}<span className="text-[11px] text-ink-400"> s</span></div></div>
          <div className="rounded-xl p-2.5 ring-1" style={{ background: `${col}14`, boxShadow: `inset 0 0 0 1px ${col}55` }}><div className="label">Current</div><div className="mt-1 text-[16px] font-semibold" style={{ color: col }}>{active === 0 ? 'N/S' : 'E/W'} {state}</div><div className="num text-[11px] text-ink-300">{ph ? Math.ceil(ph.remaining) : '–'} s left</div></div>
          <div className="rounded-xl bg-white/[0.03] p-2.5 ring-1 ring-white/5"><div className="label">Next</div><div className="mt-1 text-[16px] font-semibold text-ink-200">{active === 0 ? 'E/W' : 'N/S'}</div><div className="num text-[11px] text-ink-400">{Math.round(p.green_s[active === 0 ? 1 : 0])} s green</div></div>
        </div>
        <div className="mt-3"><PhaseBar cycle={p.cycle_s} green={p.green_s} highlight={ph?.tc} label={mode === 'adaptive' ? 'Recommended plan (live)' : 'Fixed plan (live)'} /></div>
        <div className="mt-3 grid grid-cols-4 gap-1.5">
          {row.approaches.map((ap, k) => (
            <div key={ap} className="rounded-lg bg-white/[0.03] p-1.5 text-center ring-1 ring-white/5">
              <div className="text-[10.5px] text-ink-400">{ap}</div>
              <div className="num text-[13px] font-semibold text-white">{ph ? ph.stopped[k] : 0}</div>
              <div className="text-[9.5px] text-ink-400">waiting</div>
              <div className="num text-[10px] text-cyan-300">{p.approaches[k].queue_m.toFixed(0)} m</div>
            </div>
          ))}
        </div>
        <div className="mt-2 flex items-center justify-between text-[11px] text-ink-400">
          <span>Predicted delay <b className="num text-emerald-300">{row.adaptive.delay_s.toFixed(1)} s</b> vs fixed <b className="num text-ink-200">{row.fixed.delay_s.toFixed(1)} s</b></span>
          <button className="inline-flex items-center gap-1 text-cyan-300 hover:underline" onClick={() => go('signals')}>Details <ArrowRight size={12} /></button>
        </div>
        <div className="mt-1 text-[10.5px] text-ink-400">Waiting = vehicles stopped in the twin · metres = HCM back-of-queue estimate</div>
      </Panel>
    )
  }

function FlProgress({ results }: { results: Results }) {
    const curve = results.curves['FedAvg · GRU'] ?? []
    const fed = results.runs['FedAvg · GRU']?.metrics.avg.mae, cen = results.runs['Centralised · GRU']?.metrics.avg.mae, loc = results.runs['Local-only · GRU']?.metrics.avg.mae
    const c = results.communication
    return (
      <Panel title="Federated learning progress" icon={<BrainCircuit size={14} />} sub="8 zone clients · FedAvg · secure aggregation. Validation error per round (trained offline in Python).">
        <LineArea labels={curve.map((r) => String(r.round))} height={120} xTicks={8} series={[{ name: 'FedAvg GRU validation MAE', color: '#22d3ee', values: curve.map((r) => r.val_mae), area: true }]} />
        <div className="mt-2 grid grid-cols-3 gap-2 text-center">
          <div className="rounded-lg bg-cyan-400/5 p-2 ring-1 ring-cyan-300/20"><div className="label">Federated</div><div className="num text-[16px] font-semibold text-cyan-200">{fed?.toFixed(2)}</div><div className="text-[10px] text-ink-400">test MAE</div></div>
          <div className="rounded-lg bg-white/[0.03] p-2 ring-1 ring-white/5"><div className="label">Centralised</div><div className="num text-[16px] font-semibold text-ink-200">{cen?.toFixed(2)}</div><div className="text-[10px] text-ink-400">pools raw data</div></div>
          <div className="rounded-lg bg-white/[0.03] p-2 ring-1 ring-white/5"><div className="label">Local only</div><div className="num text-[16px] font-semibold text-ink-200">{loc?.toFixed(2)}</div><div className="text-[10px] text-ink-400">no sharing</div></div>
        </div>
        <div className="mt-2 flex items-center justify-between text-[11px] text-ink-400">
          <span><Lock size={11} className="mr-1 inline" />{(c.model_bytes / 1024).toFixed(1)} KB per update · {(c.total_upload_bytes / 1e6).toFixed(1)} MB total vs {(c.raw_data_bytes / 1e6).toFixed(1)} MB raw</span>
          <button className="inline-flex items-center gap-1 text-cyan-300 hover:underline" onClick={() => go('fl/studio')}>Train live <ArrowRight size={12} /></button>
        </div>
      </Panel>
    )
  }

function QuickWhatIf({ pems, J, t }: { pems: PemsInsights; J: JunctionInfo; t: number }) {
    const [sid, setSid] = useState<ScenarioId>('accident')
    const res: WhatIf = useMemo(() => pems.whatif(J.id, t, sid, undefined, 2, 1), [pems, J.id, t, sid])
    const b = res.before.adaptive, f = res.after.adaptive
    const tiles: [string, string, string, boolean][] = [
      ['Delay', `${b.delay_s.toFixed(0)}→${f.delay_s.toFixed(0)} s`, `${res.impact.delay_change_pct >= 0 ? '+' : ''}${res.impact.delay_change_pct.toFixed(0)}%`, res.impact.delay_change_pct > 0],
      ['Queue', `${b.queue_veh.toFixed(0)}→${f.queue_veh.toFixed(0)} veh`, `${res.impact.queue_change_veh >= 0 ? '+' : ''}${res.impact.queue_change_veh.toFixed(0)}`, res.impact.queue_change_veh > 0],
      ['Congestion', `${res.before.congestion_pct.toFixed(0)}→${res.after.congestion_pct.toFixed(0)}%`, 'degree of saturation', res.after.congestion_pct > res.before.congestion_pct],
      ['Travel time', `${res.before.travel_time_s.toFixed(0)}→${res.after.travel_time_s.toFixed(0)} s`, '500 m approach', res.after.travel_time_s > res.before.travel_time_s],
    ]
    return (
      <Panel title="What-if traffic scenario" icon={<Wand2 size={14} />} sub={`${J.name} · ${res.horizon} · east approach for targeted scenarios`}>
        <div className="mb-3 flex flex-wrap gap-1.5">
          {(['accident', 'blockage', 'peak_hour', 'capacity'] as ScenarioId[]).map((s) => (
            <button key={s} onClick={() => setSid(s)} className={`rounded-lg px-2.5 py-1 text-[11.5px] font-medium ring-1 transition ${sid === s ? 'bg-cyan-400/20 text-cyan-100 ring-cyan-300/40' : 'bg-white/5 text-ink-300 ring-white/10 hover:bg-white/10'}`}>{SCENARIOS[s].label.split(' (')[0]}</button>
          ))}
        </div>
        <div className="grid grid-cols-2 gap-2">
          {tiles.map(([k, v, d, bad]) => (
            <div key={k} className="rounded-lg bg-white/[0.03] p-2 ring-1 ring-white/5">
              <div className="label">{k}</div>
              <div className="num mt-0.5 text-[14px] font-semibold text-white">{v}</div>
              <div className={`text-[10.5px] ${bad ? 'text-rose-300' : 'text-emerald-300'}`}>{d}</div>
            </div>
          ))}
        </div>
        <div className="mt-2 flex items-center justify-between rounded-lg bg-emerald-400/5 px-2.5 py-1.5 text-[11.5px] ring-1 ring-emerald-300/20">
          <span className="text-ink-300">Re-planned signals vs keeping the old plan</span><b className="num text-emerald-300">−{Math.max(0, res.impact.replan_saving_pct).toFixed(0)}% delay</b>
        </div>
        <div className="mt-2 flex justify-end"><button className="inline-flex items-center gap-1 text-[11.5px] text-cyan-300 hover:underline" onClick={() => go(`sim?sc=${sid}&j=${J.id}`)}>Open full simulator <ArrowRight size={12} /></button></div>
      </Panel>
    )
  }

function QuickExplain({ pems, sensor, t }: { pems: PemsInsights; sensor: number; t: number }) {
    const ex = useMemo(() => pems.explain(sensor, t, 2), [pems, sensor, t])
    return (
      <Panel title="AI explainability" icon={<Sparkles size={14} />} sub={`Why the model predicts this for sensor ${sensor} at ${HORIZON_LABELS[2]}`}>
        <div className="mb-3 flex items-center justify-between rounded-lg bg-white/[0.03] px-3 py-2 ring-1 ring-white/5">
          <div><div className="label">Prediction</div><div className="num text-[18px] font-semibold text-white">{ex.prediction.toFixed(0)} <span className="text-[11px] text-ink-400">veh/5 min</span></div></div>
          <div className="text-right"><div className="label">vs normal peak</div><div className="num text-[18px] font-semibold" style={{ color: ratioColor(ex.ratio) }}>{(ex.ratio * 100).toFixed(0)}%</div><div className="text-[10.5px] text-ink-400">{ex.band}</div></div>
        </div>
        <Contributions items={ex.factors.map((f) => ({ name: f.name, value: f.contribution }))} unit="veh / 5 min" />
        <p className="mt-2 text-[11.5px] leading-snug text-ink-300">{ex.reasons[3]}</p>
        <div className="mt-1 flex justify-end"><button className="inline-flex items-center gap-1 text-[11.5px] text-cyan-300 hover:underline" onClick={() => go(`xai?s=${sensor}`)}>Full explanation <ArrowRight size={12} /></button></div>
      </Panel>
    )
}

export function HomeFooterNote() {
  return <Honest>Vehicle animation, buildings and pedestrians are illustrative. Arrival rates, signal plans, forecasts, delays and queues come from the data and the models. <Cpu size={11} className="inline" /></Honest>
}
