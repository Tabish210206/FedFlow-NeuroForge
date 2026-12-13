import { useEffect, useMemo, useState } from 'react'
import { Leaf, ListOrdered, Loader2, Timer, TrafficCone, Zap } from 'lucide-react'
import { CO2_G_PER_VEH_S, type SignalControl as SC } from '../engine/insights'
import * as S from '../engine/sources'
import { LAGS, STEPS_PER_DAY, stepLabel } from '../engine/data'
import IsoTwin, { type PhaseState, type TwinApproach } from '../components/IsoTwin'
import { Bars, LineArea, PhaseBar } from '../components/charts'
import { SourceBar, SourceGate, useSource } from '../components/SourceBar'
import { Badge, Honest, KpiTile, PageHeader, Panel, Segmented, losColor, losOf } from '../ui'
import { useApp } from '../state'

export default function SignalControl({ query }: { query?: URLSearchParams }) {
  const { pems, a, settings } = useApp()
  const [ctx, setSource] = useSource(query?.get('src'))
  const [h, setH] = useState(1)
  const [fixed, setFixed] = useState(120)
  const [data, setData] = useState<SC | null>(null)
  const [sel, setSel] = useState<string>('')
  const [err, setErr] = useState<string | null>(null)
  const [live, setLive] = useState<{ f: PhaseState | null; a: PhaseState | null }>({ f: null, a: null })
  const key = S.sourceKey(ctx.src)

  useEffect(() => {
    if (!ctx.ready) return
    let on = true
    S.signalControl(ctx.src, pems, { t: ctx.t, h, fixed }).then((d) => { if (!on) return; setData(d); setErr(null); if (!d.junctions.find((j) => j.id === sel)) setSel(d.junctions[0]?.id ?? '') }).catch((e) => on && setErr(String(e.message ?? e)))
    return () => { on = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ctx.ready, ctx.t, h, fixed, key])

  const row = data?.junctions.find((j) => j.id === sel) ?? data?.junctions[0]
  const india = ctx.src.kind === 'api' ? settings.vehicleMix !== 'generic' : settings.vehicleMix === 'india'
  const leftHand = settings.drive === 'left' || (settings.drive === 'auto' && ctx.src.kind === 'api' && ctx.src.city === 'mumbai')

  // through-the-day comparison for the selected junction (browser engine only: 33 plans)
  const day = useMemo(() => {
    if (ctx.src.kind !== 'pems' || !row) return null
    const d0 = Math.floor((ctx.t - LAGS) / STEPS_PER_DAY)
    const pts: { label: string; ad: number; fx: number; c: number; qa: number; qf: number }[] = []
    for (let k = 6 * 12; k <= 22 * 12; k += 6) {
      const t = LAGS + d0 * STEPS_PER_DAY + k
      const r = pems.signalControl(t, h, fixed).junctions.find((j) => j.id === row.id)!
      pts.push({ label: stepLabel(a.test.t0 + t, false), ad: r.adaptive.delay_s, fx: r.fixed.delay_s, c: r.adaptive.cycle_s, qa: r.adaptive.queue_veh, qf: r.fixed.queue_veh })
    }
    return pts
  }, [ctx.src.kind, ctx.t, row?.id, h, fixed, pems, a])

  const tw = (mode: 'a' | 'f'): { ap: TwinApproach[]; plan: { cycle: number; green: [number, number] } } | null => {
    if (!row) return null
    const p = mode === 'a' ? row.adaptive : row.fixed
    const ap = ['N', 'S', 'E', 'W'].map((l) => { const k = row.approaches.indexOf(l); return k < 0 ? { label: l as TwinApproach['label'], vph: 0, ratio: 0, tag: 'no detector' } : { label: l as TwinApproach['label'], vph: row.forecast_vph[k], ratio: p.approaches[k].x, tag: `x=${p.approaches[k].x.toFixed(2)} · ${p.approaches[k].delay_s.toFixed(0)} s wait` } })
    return { ap, plan: { cycle: p.cycle_s, green: [p.green_s[0], p.green_s[1]] } }
  }
  const totals = data ? {
    qa: data.junctions.reduce((x, r) => x + r.adaptive.queue_veh, 0), qf: data.junctions.reduce((x, r) => x + r.fixed.queue_veh, 0),
    over: data.junctions.filter((r) => r.adaptive.oversaturated).length,
    co2: data.junctions.reduce((x, r) => x + Math.max(0, r.fixed.delay_s - r.adaptive.delay_s) * r.forecast_vph.reduce((p, q) => p + q, 0) * CO2_G_PER_VEH_S, 0) / 1000,
  } : null
  const A = tw('a'), F = tw('f')

  return (
    <div className="space-y-4">
      <PageHeader kicker={<><TrafficCone size={13} /> Adaptive traffic signal intelligence</>} title="Forecast-driven signal timing, junction by junction"
        sub="Each junction's next-interval demand comes from the federated model. The optimiser picks the cycle and green split with the lowest predicted delay and compares it with a fixed-time plan, both scored with the HCM 2000 delay and queue model."
        right={<Badge tone="warn">Recommendations only · no hardware is controlled</Badge>} />
      <SourceBar ctx={ctx} onChange={setSource}>
        {ctx.ready && (
          <>
            <Segmented<number> value={h} onChange={setH} options={[{ value: 0, label: 'Plan on +1 step' }, { value: 1, label: '+3 steps' }, { value: 2, label: '+6 steps' }]} />
            <label className="flex items-center gap-2 text-[12px] text-ink-300">Fixed plan<select value={fixed} onChange={(e) => setFixed(Number(e.target.value))}>{[60, 90, 120, 150].map((c) => <option key={c} value={c}>{c} s</option>)}</select></label>
          </>
        )}
      </SourceBar>
      <SourceGate ctx={ctx}>
        {err && <div className="card p-4 text-[13px] text-rose-300">{err}</div>}
        {!data || !row || !A || !F || !totals ? <div className="card flex h-60 items-center justify-center gap-2 text-ink-400"><Loader2 className="animate-spin" size={18} /> Optimising signal plans…</div> : (
          <>
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
              <KpiTile label="Mean delay saving" value={`${data.mean_saving_pct.toFixed(0)}%`} unit={`vs fixed ${fixed} s`} color="#34d399" icon={<Timer size={15} />} sub={`${data.junctions.length} junctions · forecast ${data.horizon}`} />
              <KpiTile label="Vehicles queued" value={totals.qa.toFixed(0)} unit={`vs ${totals.qf.toFixed(0)} fixed`} icon={<ListOrdered size={15} />} sub="HCM back-of-queue, all junctions" />
              <KpiTile label="Oversaturated" value={totals.over} unit={`of ${data.junctions.length}`} color={totals.over ? '#f87171' : '#34d399'} icon={<Zap size={15} />} sub="demand above capacity even with the best plan" />
              <KpiTile label="CO₂ avoided (est.)" value={totals.co2.toFixed(1)} unit="kg / h" color="#a3e635" icon={<Leaf size={15} />} sub="idling 0.65 g per vehicle-second of delay saved" />
            </div>

            <div className="grid gap-4 xl:grid-cols-2">
              {[{ k: 'f', t: `Fixed-time ${fixed} s`, d: F, p: row.fixed }, { k: 'a', t: 'Adaptive AI plan', d: A, p: row.adaptive }].map(({ k, t, d, p }) => {
                const ph = k === 'a' ? live.a : live.f
                return (
                  <div key={k} className={`card neon-edge relative overflow-hidden p-0 ${k === 'a' ? 'ring-1 ring-cyan-300/30' : ''}`}>
                    <IsoTwin key={`${row.id}-${leftHand}-${india}`} approaches={d.ap} plan={d.plan} height={360} seed={21} india={india} leftHand={leftHand} speed={settings.twinSpeed} onPhase={(s) => setLive((v) => (k === 'a' ? { ...v, a: s } : { ...v, f: s }))}>
                      <div className="glass absolute left-3 top-3 px-3 py-1.5">
                        <div className={`hud-title ${k === 'a' ? '' : '!text-ink-300'}`}>{t}</div>
                        <div className="text-[11px] text-ink-300">{row.id} · cycle {p.cycle_s} s · N/S {Math.round(p.green_s[0])} s · E/W {Math.round(p.green_s[1])} s</div>
                      </div>
                      <div className="glass absolute bottom-3 left-3 right-3 flex items-center justify-between gap-3 px-3 py-1.5 text-[11.5px]">
                        <span className="text-ink-300">Predicted delay <b className="num text-white">{p.delay_s.toFixed(1)} s</b>/veh · queue <b className="num text-white">{p.queue_veh.toFixed(0)}</b> veh</span>
                        <span className="text-ink-300">Stopped now in twin: <b className="num text-white">{ph ? ph.stopped.reduce((x, y) => x + y, 0) : 0}</b> · served <b className="num text-white">{ph?.served ?? 0}</b></span>
                      </div>
                    </IsoTwin>
                  </div>
                )
              })}
            </div>
            <Honest>Both twins receive identical random arrivals (same seed) at the forecast demand; only the signal plan differs, so the difference in waiting vehicles comes from the plan. The headline delay numbers come from the HCM model, not from the animation.</Honest>

            <div className="grid gap-4 xl:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
              <Panel title="Intersection-wise prioritisation" icon={<ListOrdered size={14} />} sub="Ranked by pressure: the highest demand ÷ capacity on any approach under the adaptive plan. Click a row to inspect it.">
                <div className="overflow-x-auto">
                  <table className="w-full text-[12px]">
                    <thead><tr className="text-left text-[10.5px] uppercase tracking-wider text-ink-400"><th className="py-1.5">#</th><th>Junction</th><th>Priority phase</th><th>Cycle · greens</th><th className="text-right">Delay A / F</th><th className="text-right">Queue</th><th className="text-right">Saving</th><th className="text-right">LOS</th></tr></thead>
                    <tbody>
                      {data.junctions.map((r) => {
                        const los = losOf(r.adaptive.delay_s)
                        return (
                          <tr key={r.id} onClick={() => setSel(r.id)} className={`cursor-pointer border-t border-white/5 transition hover:bg-white/[0.04] ${r.id === row.id ? 'bg-cyan-400/[0.07]' : ''}`}>
                            <td className="num py-1.5 text-ink-400">{r.priority_rank}</td>
                            <td className="text-white">{r.id}<div className="text-[10.5px] text-ink-400">{r.zone}</div></td>
                            <td><span className={`rounded px-1.5 py-0.5 text-[10.5px] font-semibold ${r.pressure > 0.95 ? 'bg-rose-400/15 text-rose-300' : r.pressure > 0.8 ? 'bg-amber-400/15 text-amber-300' : 'bg-emerald-400/10 text-emerald-300'}`}>{r.priority_phase} · x={r.pressure.toFixed(2)}</span></td>
                            <td className="num text-ink-300">{r.adaptive.cycle_s}s · {Math.round(r.adaptive.green_s[0])}/{Math.round(r.adaptive.green_s[1])}</td>
                            <td className="num text-right"><span className="text-emerald-300">{r.adaptive.delay_s.toFixed(0)}</span><span className="text-ink-400"> / {r.fixed.delay_s.toFixed(0)} s</span></td>
                            <td className="num text-right text-ink-300">{r.adaptive.queue_veh.toFixed(0)}</td>
                            <td className={`num text-right ${r.delay_saving_pct > 0 ? 'text-emerald-300' : 'text-ink-400'}`}>{r.delay_saving_pct.toFixed(0)}%</td>
                            <td className="text-right"><span className="num font-semibold" style={{ color: losColor(los) }}>{los}</span></td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              </Panel>
              <Panel title={`${row.id} · approaches`} sub="Demand now → forecast (veh/h) and the predicted wait per approach">
                <Bars groups={row.approaches} unit=" veh/h" height={130} series={[{ name: 'Now', color: '#64748b', values: row.now_vph }, { name: `Forecast ${data.horizon}`, color: '#22d3ee', values: row.forecast_vph }]} />
                <div className="mt-2"><Bars groups={row.approaches} unit=" s" height={120} series={[{ name: `Wait · fixed ${fixed} s`, color: '#64748b', values: row.fixed.approaches.map((x) => x.delay_s) }, { name: 'Wait · adaptive', color: '#34d399', values: row.adaptive.approaches.map((x) => x.delay_s) }]} /></div>
                <div className="mt-3 space-y-2">
                  <PhaseBar label={`Fixed ${fixed} s`} cycle={row.fixed.cycle_s} green={row.fixed.green_s} highlight={live.f?.tc} />
                  <PhaseBar label="Adaptive (recommended)" cycle={row.adaptive.cycle_s} green={row.adaptive.green_s} highlight={live.a?.tc} />
                </div>
                <div className="mt-2 text-[11.5px] text-ink-300">Congestion-aware switching: next priority goes to <b className="text-cyan-200">{row.priority_phase}</b> (higher degree of saturation).</div>
              </Panel>
            </div>

            {day && (
              <div className="grid gap-4 lg:grid-cols-2">
                <Panel title="Fixed vs adaptive through the day" sub={`${row.id} · predicted control delay every 30 min, 06:00–22:00 (s/veh)`}>
                  <LineArea labels={day.map((p) => p.label)} height={180} unit=" s" xTicks={8} series={[{ name: `Fixed ${fixed} s`, color: '#94a3b8', values: day.map((p) => p.fx) }, { name: 'Adaptive', color: '#34d399', values: day.map((p) => p.ad), area: true }]} />
                </Panel>
                <Panel title="Recommended cycle and queue" sub="Longer cycles at the peaks, shorter when demand is light">
                  <LineArea labels={day.map((p) => p.label)} height={180} xTicks={8} series={[{ name: 'Adaptive cycle (s)', color: '#a78bfa', values: day.map((p) => p.c) }, { name: 'Queue adaptive (veh)', color: '#22d3ee', values: day.map((p) => p.qa), area: true }, { name: 'Queue fixed (veh)', color: '#f87171', values: day.map((p) => p.qf), dashed: true }]} />
                </Panel>
              </div>
            )}
            <Honest>{data.label} Assumptions: two-phase signal (N/S, E/W), 10 s lost time per cycle (3 s amber + 2 s all-red per phase), 1800 veh/h/lane saturation flow, 7 s minimum green, lanes sized so each approach can serve its normal peak with about half the green. {ctx.src.kind === 'pems' ? 'PeMS08 junctions are illustrative: the four busiest detectors of each zone act as N, S, E, W approaches, each carrying a quarter of the detector flow.' : 'Junctions come from the junction_id / approach columns of the uploaded CSV; a detector without them is treated as a four-way junction.'}</Honest>
          </>
        )}
      </SourceGate>
    </div>
  )
}
