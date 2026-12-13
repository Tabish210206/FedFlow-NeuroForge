import { useEffect, useMemo, useState } from 'react'
import { AlertTriangle, ArrowRight, CarFront, CloudRain, Construction, Loader2, TrendingUp, Users, Wand2 } from 'lucide-react'
import { SCENARIOS, type JunctionInfo, type ScenarioId, type WhatIf } from '../engine/insights'
import * as S from '../engine/sources'
import IsoTwin, { ratioColor, type TwinApproach } from '../components/IsoTwin'
import { Bars, LineArea, PhaseBar } from '../components/charts'
import { SourceBar, SourceGate, useSource } from '../components/SourceBar'
import { Badge, Honest, PageHeader, Panel, Segmented, losColor, losOf } from '../ui'
import { useApp } from '../state'

const ICONS: Record<ScenarioId, typeof Wand2> = { peak_hour: TrendingUp, density: Users, directional: ArrowRight, accident: CarFront, blockage: Construction, capacity: CloudRain }
const INTENSITY_LABEL: Record<ScenarioId, (v: number) => string> = {
  peak_hour: (v) => `+${Math.round(v * 100)}% ramp in recent demand`, density: (v) => `+${Math.round(v * 100)}% vehicles on every approach`, directional: (v) => `+${Math.round(v * 100)}% from the chosen direction`,
  accident: (v) => `${Math.round(v * 100)}% of the approach capacity lost`, blockage: (v) => `${Math.round(v * 100)}% of the approach blocked`, capacity: (v) => `${Math.round(v * 100)}% capacity lost on all approaches`,
}

export default function Simulations({ query }: { query: URLSearchParams }) {
  const { pems, settings } = useApp()
  const [ctx, setSource] = useSource(query.get('src'))
  const [js, setJs] = useState<JunctionInfo[]>([])
  const [jid, setJid] = useState(query.get('j') || '')
  const [sid, setSid] = useState<ScenarioId>((query.get('sc') as ScenarioId) in SCENARIOS ? (query.get('sc') as ScenarioId) : 'accident')
  const [inten, setInten] = useState(SCENARIOS[sid].def)
  const [target, setTarget] = useState(2)
  const [h, setH] = useState(1)
  const [res, setRes] = useState<WhatIf | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => { if (!ctx.ready) return; S.junctions(ctx.src, pems).then((l) => { setJs(l); if (!l.find((j) => j.id === jid)) setJid(l[0]?.id ?? '') }).catch((e) => setErr(String(e.message ?? e))) // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ctx.ready, S.sourceKey(ctx.src)])
  useEffect(() => {
    if (!ctx.ready || !jid) return
    let live = true
    setBusy(true); setErr(null)
    const id = setTimeout(() => {
      S.whatif(ctx.src, pems, { junction: jid, t: ctx.t, scenario: sid, intensity: inten, target, h })
        .then((r) => { if (live) setRes(r) }).catch((e) => { if (live) setErr(String(e.message ?? e)) }).finally(() => live && setBusy(false))
    }, ctx.src.kind === 'api' ? 250 : 0)
    return () => { live = false; clearTimeout(id) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ctx.ready, jid, ctx.t, sid, inten, target, h, S.sourceKey(ctx.src)])

  const india = ctx.src.kind === 'api' ? settings.vehicleMix !== 'generic' : settings.vehicleMix === 'india'
  const leftHand = settings.drive === 'left' || (settings.drive === 'auto' && ctx.src.kind === 'api' && ctx.src.city === 'mumbai')
  const J = js.find((j) => j.id === jid)
  const tw = useMemo(() => {
    if (!res) return null
    const mk = (side: WhatIf['before']): TwinApproach[] => res.junction.approaches.slice(0, 4).map((l, k) => ({ label: (['N', 'S', 'E', 'W'].includes(l) ? l : 'NSEW'[k]) as TwinApproach['label'], vph: side.demand_vph[k], ratio: side.adaptive.approaches[k].x, tag: `queue ${side.adaptive.approaches[k].queue_veh.toFixed(0)} veh · x=${side.adaptive.approaches[k].x.toFixed(2)}` }))
    // the twin always draws a four-way junction: order the approaches N, S, E, W
    const order = (arr: TwinApproach[]) => ['N', 'S', 'E', 'W'].map((l) => arr.find((x) => x.label === l) ?? { label: l as TwinApproach['label'], vph: 0, ratio: 0, tag: 'no detector' })
    const tIdx = ['N', 'S', 'E', 'W'].indexOf(res.scenario.target)
    return { before: order(mk(res.before)), after: order(mk(res.after)), incident: SCENARIOS[res.scenario.id].kind === 'capacity' ? { approach: res.scenario.id === 'capacity' ? 0 : Math.max(0, tIdx), kind: (res.scenario.id === 'capacity' ? 'capacity' : res.scenario.id === 'blockage' ? 'blockage' : 'accident') as 'accident' | 'blockage' | 'capacity' } : null }
  }, [res])

  const sc = SCENARIOS[sid]
  return (
    <div className="space-y-4">
      <PageHeader kicker={<><Wand2 size={13} /> What-if traffic scenario simulator</>} title="Test a scenario before it happens"
        sub="Pick a junction, a moment and an event. FedFlow perturbs the real inputs, runs the trained federated model, re-optimises the signal plan and reports congestion, waiting time, queues, flow and the knock-on effect on neighbouring roads."
        right={<Badge tone="warn">SIMULATED · formulas and assumptions shown below</Badge>} />
      <SourceBar ctx={ctx} onChange={setSource}>
        {ctx.ready && <Segmented<number> value={h} onChange={setH} options={(res?.horizons ?? ['+5 min', '+15 min', '+30 min', '+60 min']).map((l, i) => ({ value: i, label: l }))} />}
      </SourceBar>
      <SourceGate ctx={ctx}>
        <div className="grid gap-4 xl:grid-cols-[340px_minmax(0,1fr)]">
          <div className="space-y-4">
            <Panel title="1 · Junction" icon={<Wand2 size={14} />}>
              <select className="w-full" value={jid} onChange={(e) => setJid(e.target.value)} aria-label="Junction">{js.map((j) => <option key={j.id} value={j.id}>{j.name} · {j.zone}</option>)}</select>
              {J && <div className="mt-2 text-[11.5px] text-ink-400">Approaches: {J.approaches.map((x) => `${x.label} (sensor ${x.sensor})`).join(' · ')}{J.assumed_four_way ? ' · illustrative junction built from real detectors' : ''}</div>}
            </Panel>
            <Panel title="2 · Scenario">
              <div className="grid grid-cols-2 gap-2">
                {(Object.keys(SCENARIOS) as ScenarioId[]).map((k) => {
                  const Icon = ICONS[k]
                  return (
                    <button key={k} onClick={() => { setSid(k); setInten(SCENARIOS[k].def) }}
                      className={`flex flex-col items-start gap-1.5 rounded-xl p-2.5 text-left ring-1 transition ${sid === k ? 'bg-cyan-400/15 ring-cyan-300/50 shadow-[0_0_20px_-6px_#22d3ee]' : 'bg-white/[0.03] ring-white/10 hover:bg-white/[0.06]'}`}>
                      <Icon size={17} className={sid === k ? 'text-cyan-300' : 'text-ink-400'} />
                      <span className="text-[12px] font-medium leading-tight text-white">{SCENARIOS[k].label}</span>
                    </button>
                  )
                })}
              </div>
              <div className="mt-3">
                <div className="mb-1 flex justify-between text-[12px]"><span className="text-ink-300">Intensity</span><span className="num text-white">{INTENSITY_LABEL[sid](inten)}</span></div>
                <input type="range" min={0} max={1} step={0.05} value={inten} onChange={(e) => setInten(Number(e.target.value))} aria-label="Intensity" />
              </div>
              {sc.targeted && J && (
                <div className="mt-3">
                  <div className="mb-1 text-[12px] text-ink-300">Affected approach</div>
                  <Segmented<number> value={target} onChange={setTarget} options={J.approaches.map((x, k) => ({ value: k, label: x.label }))} />
                </div>
              )}
              <p className="mt-3 text-[11.5px] leading-snug text-ink-400">{sc.what}</p>
            </Panel>
            {res && (
              <Panel title="Neighbouring roads" icon={<AlertTriangle size={14} />} sub={res.impact.diverted_vph ? `${res.impact.diverted_vph.toFixed(0)} veh/h diverted to nearby roads` : 'Extra outflow passed downstream (half of the added demand)'}>
                <div className="space-y-1.5">
                  {res.neighbours.map((n) => (
                    <div key={n.sensor} className="grid grid-cols-[72px_1fr_76px] items-center gap-2 text-[11.5px]">
                      <span className="text-ink-300">Sensor {n.sensor}</span>
                      <div className="relative h-2 rounded bg-white/5">
                        <div className="absolute inset-y-0 left-0 rounded" style={{ width: `${Math.min(100, n.after_ratio * 80)}%`, background: ratioColor(n.after_ratio), opacity: 0.45 }} />
                        <div className="absolute inset-y-0 left-0 rounded" style={{ width: `${Math.min(100, n.before_ratio * 80)}%`, background: ratioColor(n.before_ratio) }} />
                      </div>
                      <span className="num text-right text-ink-300">{Math.round(n.before_ratio * 100)}→<span style={{ color: ratioColor(n.after_ratio) }}>{Math.round(n.after_ratio * 100)}%</span></span>
                    </div>
                  ))}
                </div>
                <div className="mt-2 text-[10.5px] text-ink-400">% of each sensor's normal peak, forecast at {res.horizon}</div>
              </Panel>
            )}
          </div>

          <div className="space-y-4">
            {err && <div className="card p-4 text-[13px] text-rose-300">{err}</div>}
            {!res && <div className="card flex h-60 items-center justify-center gap-2 text-ink-400"><Loader2 className="animate-spin" size={18} /> Running the model…</div>}
            {res && tw && (
              <>
                <div className="grid gap-4 2xl:grid-cols-2">
                  <TwinCard title="Current traffic" sub={`${res.time} · forecast ${res.horizon}`} approaches={tw.before} plan={res.before.adaptive} india={india} leftHand={leftHand} speed={settings.twinSpeed} />
                  <TwinCard title={`After: ${res.scenario.label}`} sub={res.after.kept_incumbent ? 'current plan kept (no better plan found)' : `signals re-optimised: ${res.after.adaptive.cycle_s} s cycle`} approaches={tw.after} plan={res.after.adaptive} india={india} leftHand={leftHand} incident={tw.incident} speed={settings.twinSpeed} alert busy={busy} />
                </div>
                <Compare res={res} />
                <div className="grid gap-4 lg:grid-cols-2">
                  <Panel title="Queue length per approach" sub="HCM 2000 back-of-queue, vehicles (re-optimised plan)">
                    <Bars groups={res.junction.approaches} unit=" veh" series={[{ name: 'Current', color: '#22d3ee', values: res.before.adaptive.approaches.map((x) => x.queue_veh) }, { name: 'After scenario', color: '#f87171', values: res.after.adaptive.approaches.map((x) => x.queue_veh) }]} />
                  </Panel>
                  <Panel title="Predicted junction flow" sub="Total demand at each horizon from the federated model (veh/h)">
                    <LineArea labels={res.horizons} height={150} unit=" veh/h" series={[{ name: 'Current', color: '#22d3ee', values: res.before.forecast_total, area: true }, { name: 'Scenario inputs', color: '#f87171', values: res.after.forecast_total, dashed: true }]} />
                  </Panel>
                </div>
                <Panel title="Signal recommendation" sub="Cycle 40–150 s and green split chosen to minimise HCM control delay for the scenario demand and capacity">
                  <div className="grid gap-4 lg:grid-cols-3">
                    <PhaseBar label="Current adaptive plan" cycle={res.before.adaptive.cycle_s} green={res.before.adaptive.green_s} />
                    <PhaseBar label="Old plan kept under the scenario" cycle={res.after.unchanged_plan!.cycle_s} green={res.after.unchanged_plan!.green_s} />
                    <PhaseBar label="Re-optimised for the scenario" cycle={res.after.adaptive.cycle_s} green={res.after.adaptive.green_s} />
                  </div>
                  <div className="mt-3 grid gap-2 text-[12px] sm:grid-cols-3">
                    <div className="rounded-lg bg-white/[0.03] p-2.5 ring-1 ring-white/5">Old plan under the scenario: <b className="num text-rose-300">{res.after.unchanged_plan!.delay_s.toFixed(1)} s</b>/veh</div>
                    <div className="rounded-lg bg-white/[0.03] p-2.5 ring-1 ring-white/5">Re-optimised: <b className="num text-emerald-300">{res.after.adaptive.delay_s.toFixed(1)} s</b>/veh <span className="text-ink-400">({res.impact.replan_saving_pct.toFixed(0)}% less)</span></div>
                    <div className="rounded-lg bg-white/[0.03] p-2.5 ring-1 ring-white/5">Fixed 120 s plan: <b className="num text-ink-200">{res.after.fixed.delay_s.toFixed(1)} s</b>/veh <span className="text-ink-400">(adaptive {res.impact.adaptive_vs_fixed_pct.toFixed(0)}% better)</span></div>
                  </div>
                </Panel>
                <details className="card p-4 text-[12px] text-ink-300">
                  <summary className="cursor-pointer font-semibold text-white">Assumptions and method (for the jury)</summary>
                  <ul className="mt-2 grid gap-1 sm:grid-cols-2">{Object.entries(res.assumptions).map(([k, v]) => <li key={k}><span className="text-ink-400">{k.replace(/_/g, ' ')}:</span> {String(v)}</li>)}</ul>
                  <Honest>{res.label} Provenance: {res.provenance}. The congestion % is the highest degree of saturation (demand / capacity) on any approach.</Honest>
                </details>
              </>
            )}
          </div>
        </div>
      </SourceGate>
    </div>
  )
}

function TwinCard({ title, sub, approaches, plan, india, leftHand, incident = null, speed, alert, busy }: { title: string; sub: string; approaches: TwinApproach[]; plan: { cycle_s: number; green_s: number[] }; india: boolean; leftHand: boolean; incident?: { approach: number; kind: 'accident' | 'blockage' | 'capacity' } | null; speed: number; alert?: boolean; busy?: boolean }) {
  return (
    <div className={`card neon-edge relative overflow-hidden p-0 ${alert ? 'ring-1 ring-rose-400/30' : ''}`}>
      <IsoTwin key={`${leftHand}-${india}`} approaches={approaches} plan={{ cycle: plan.cycle_s, green: [plan.green_s[0], plan.green_s[1]] }} incident={incident} india={india} leftHand={leftHand} height={340} seed={11} speed={speed} showLabels>
        <div className="glass absolute left-3 top-3 px-3 py-1.5">
          <div className={`hud-title ${alert ? '!text-rose-300' : ''}`}>{title}</div>
          <div className="text-[11px] text-ink-300">{sub}</div>
        </div>
        {busy && <div className="absolute right-3 top-3"><Loader2 className="animate-spin text-cyan-300" size={16} /></div>}
      </IsoTwin>
    </div>
  )
}

function Compare({ res }: { res: WhatIf }) {
  const b = res.before, a = res.after
  const rows: [string, string, number, number, string, boolean][] = [
    ['Predicted congestion', 'highest demand / capacity', b.congestion_pct, a.congestion_pct, '%', true],
    ['Average waiting time', 'HCM control delay per vehicle', b.adaptive.delay_s, a.adaptive.delay_s, 's', true],
    ['Queue length', 'all approaches, back of queue', b.adaptive.queue_veh, a.adaptive.queue_veh, 'veh', true],
    ['Traffic flow', 'demand reaching the junction', b.demand_vph.reduce((x, y) => x + y, 0), a.demand_vph.reduce((x, y) => x + y, 0), 'veh/h', false],
    ['Travel time', '500 m approach + delay', b.travel_time_s, a.travel_time_s, 's', true],
  ]
  const losB = losOf(b.adaptive.delay_s), losA = losOf(a.adaptive.delay_s)
  return (
    <div className="card neon-edge p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="text-[13.5px] font-semibold text-white">Current traffic vs after simulation</div>
        <div className="flex items-center gap-2 text-[12px]">
          <span className="rounded-md px-2 py-0.5 font-semibold" style={{ color: losColor(losB), background: `${losColor(losB)}1a` }}>LOS {losB}</span><ArrowRight size={13} className="text-ink-400" />
          <span className="rounded-md px-2 py-0.5 font-semibold" style={{ color: losColor(losA), background: `${losColor(losA)}1a` }}>LOS {losA}</span>
          {a.adaptive.oversaturated && <Badge tone="bad">oversaturated</Badge>}
        </div>
      </div>
      <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-6">
        {rows.map(([k, hint, v0, v1, u, worseUp]) => {
          const d = v0 ? ((v1 - v0) / v0) * 100 : 0
          const bad = worseUp ? d > 0.5 : false
          return (
            <div key={k} className="rounded-xl bg-white/[0.03] p-3 ring-1 ring-white/5">
              <div className="label">{k}</div>
              <div className="mt-1.5 flex items-baseline gap-1.5"><span className="num text-[13px] text-ink-300">{v0.toFixed(0)}</span><ArrowRight size={12} className="text-ink-400" /><span className="num text-[20px] font-semibold text-white">{v1.toFixed(0)}</span><span className="text-[11px] text-ink-400">{u}</span></div>
              <div className={`num mt-0.5 text-[11.5px] ${bad ? 'text-rose-300' : 'text-emerald-300'}`}>{d >= 0 ? '+' : ''}{d.toFixed(0)}%</div>
              <div className="mt-0.5 text-[10.5px] text-ink-400">{hint}</div>
            </div>
          )
        })}
        <div className="rounded-xl bg-emerald-400/[0.07] p-3 ring-1 ring-emerald-300/25">
          <div className="label !text-emerald-300">Estimated improvement</div>
          <div className="num mt-1.5 text-[22px] font-semibold text-emerald-300 kpi-glow">−{Math.max(0, res.impact.replan_saving_pct).toFixed(0)}%</div>
          <div className="text-[10.5px] text-ink-300">delay with re-optimised signals vs keeping the old plan · ≈{Math.max(0, res.impact.co2_saved_kg_15min).toFixed(1)} kg CO₂ per 15 min</div>
        </div>
      </div>
    </div>
  )
}
