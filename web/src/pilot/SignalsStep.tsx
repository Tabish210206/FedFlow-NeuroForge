import { useEffect, useMemo, useState } from 'react'
import { Clock3, FlaskConical, Gauge as GaugeIcon, Timer, TrafficCone } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Badge, Card, Stat } from '../ui'
import { api, fmt, peakStep, type Junction, type Signals } from './api'
import { usePilot } from './store'
import { tooltipStyle } from './charts'

const LOST_HALF = 5 // s amber + all-red after each phase (the engine assumes 10 s lost time per cycle)

export function SignalsStep() {
  const p = usePilot()
  const s = p.sum!
  const trained = !!s.trained?.length
  const [h, setH] = useState(1), [lanes, setLanes] = useState(1), [fixedC, setFixedC] = useState(120)
  const [t, setT] = useState<number | null>(() => peakStep(s))
  const [g, setG] = useState<Signals | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [speed, setSpeed] = useState(8)
  const T = s.steps ?? 0

  useEffect(() => {
    if (!trained) return
    const id = setTimeout(() => api<Signals>(`/cities/${p.city}/signals?h=${h}&lanes=${lanes}&fixed_cycle=${fixedC}${t != null ? `&t=${t}` : ''}`).then((d) => { setG(d); setErr(null) }).catch((e) => setErr(e.message)), 120)
    return () => clearTimeout(id)
  }, [p.city, h, lanes, fixedC, t, trained])

  const totals = useMemo(() => {
    if (!g) return null
    let a = 0, f = 0
    for (const j of g.junctions) { const q = j.predicted_vph.reduce((x, y) => x + y, 0); a += (q * j.adaptive.delay_s) / 3600; f += (q * j.fixed.delay_s) / 3600 }
    return { a, f }
  }, [g])

  if (!trained) return <Card title="Train a model first" subtitle="Signal plans are computed from the federated forecast of each junction." />
  if (!g) return <Card title="Computing signal plans…">{err && <p className="text-red-300">{err}</p>}</Card>
  const bars = [...g.junctions].sort((x, y) => y.fixed.delay_s - x.fixed.delay_s).slice(0, 16).map((j) => ({ j: j.junction.length > 14 ? j.junction.slice(0, 13) + '…' : j.junction, adaptive: j.adaptive.delay_s, fixed: j.fixed.delay_s }))
  const hz = s.horizons ?? []

  return (
    <div className="space-y-5">
      <div className="flex items-start gap-3 rounded-xl bg-amber-400/[0.08] px-4 py-3 text-[12.5px] text-amber-100 ring-1 ring-amber-400/25">
        <FlaskConical size={17} className="mt-0.5 shrink-0 text-amber-300" />
        <div><b className="text-amber-300">SIMULATED.</b> {g.label} Two-phase signal (N/S then E/W), Webster split on the forecast, scored with the {g.assumptions.delay_model} against a fixed {g.assumptions.fixed_cycle_s}-second plan. {g.assumptions.saturation_vph_per_lane} veh/h/lane saturation.</div>
      </div>
      <Card title="Smart signal recommendation engine" subtitle={`Plans for ${g.horizon} ahead at ${g.time.slice(0, 16)}, from the federated forecast. Scored on ${g.junctions[0]?.scored_on ?? '–'}.`}
        right={
          <div className="flex flex-wrap items-center gap-3 text-[12px] text-ink-300">
            <label className="flex items-center gap-1.5">Horizon<select value={h} onChange={(e) => setH(Number(e.target.value))}>{hz.map((x, i) => <option key={x} value={i}>{x}</option>)}</select></label>
            <label className="flex items-center gap-1.5">Lanes<select value={lanes} onChange={(e) => setLanes(Number(e.target.value))}>{[1, 2, 3].map((x) => <option key={x}>{x}</option>)}</select></label>
            <label className="flex items-center gap-1.5">Fixed plan<select value={fixedC} onChange={(e) => setFixedC(Number(e.target.value))}>{[60, 90, 120, 150].map((x) => <option key={x} value={x}>{x} s</option>)}</select></label>
          </div>}>
        <div className="flex items-center gap-3">
          <Clock3 size={15} className="text-ink-400" />
          <input type="range" min={12} max={T} value={t ?? T} onChange={(e) => setT(Number(e.target.value) >= T ? null : Number(e.target.value))} className="flex-1" />
          <span className="num w-40 text-right text-[12.5px] text-sky-300">{t == null ? 'latest reading' : g.time.slice(0, 16)}</span>
        </div>
        <p className="mt-1 text-[11px] text-ink-400">Pick a past moment to score plans against what actually happened; “latest” plans beyond the data, scored on the forecast itself.</p>
      </Card>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Stat label="Junctions planned" value={g.junctions.length} icon={<TrafficCone size={16} />} hint={g.junctions.some((j) => j.assumed_four_way) ? 'some single detectors: assumed 4-way' : 'from junction/approach columns'} />
        <Stat label="Mean delay change" value={`${g.mean_delay_change_pct > 0 ? '+' : ''}${g.mean_delay_change_pct}%`} tone={g.mean_delay_change_pct < 0 ? 'good' : 'bad'} hint={`adaptive vs fixed ${fixedC} s plan`} icon={<GaugeIcon size={16} />} />
        <Stat label="Vehicle-hours of delay" value={totals ? fmt(totals.a, 1) : '–'} unit="per hour" tone="brand" hint={totals ? `vs ${fmt(totals.f, 1)} with the fixed plan (simulated)` : ''} icon={<Timer size={16} />} />
        <div className="card p-4"><div className="label">Animation speed</div><div className="mt-2 flex gap-1">{[1, 4, 8, 20].map((x) => <button key={x} onClick={() => setSpeed(x)} className={`rounded-lg px-2.5 py-1 text-[12px] ${speed === x ? 'bg-sky-500 text-ink-950' : 'bg-white/5 text-ink-300'}`}>{x}×</button>)}</div><div className="mt-2 text-[11.5px] text-ink-400">signal heads below run the recommended cycles</div></div>
      </div>

      <Card title="Average delay per vehicle" subtitle="Recommended (adaptive) plan vs the fixed plan, per junction (seconds).">
        <div className="h-64">
          <ResponsiveContainer>
            <BarChart data={bars} margin={{ left: -8, right: 8, top: 8 }} barGap={2}>
              <CartesianGrid vertical={false} /><XAxis dataKey="j" tickLine={false} axisLine={false} interval={0} angle={bars.length > 10 ? -20 : 0} textAnchor={bars.length > 10 ? 'end' : 'middle'} height={bars.length > 10 ? 50 : 30} />
              <YAxis tickLine={false} axisLine={false} width={40} unit=" s" /><Tooltip contentStyle={tooltipStyle} formatter={(v) => `${fmt(Number(v), 1)} s`} /><Legend />
              <Bar isAnimationActive={false} dataKey="fixed" name={`Fixed ${fixedC} s`} fill="#64748b" radius={[4, 4, 0, 0]} />
              <Bar isAnimationActive={false} dataKey="adaptive" name="Recommended" fill="#34d399" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>

      <JunctionGrid junctions={g.junctions.slice(0, 24)} speed={speed} />
      <p className="text-[11.5px] text-ink-400">{g.assumptions.single_detector_rule}.</p>
    </div>
  )
}

/** Owns the animation clock, so only the signal cards re-render at 10 fps. */
function JunctionGrid({ junctions, speed }: { junctions: Junction[]; speed: number }) {
  const [clock, setClock] = useState(0)
  useEffect(() => {
    let raf = 0, last = performance.now()
    const tick = (now: number) => { if (now - last > 100) { setClock((c) => c + ((now - last) / 1000) * speed); last = now } raf = requestAnimationFrame(tick) }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [speed])
  return <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">{junctions.map((j) => <JunctionCard key={j.junction} j={j} clock={clock} />)}</div>
}

function phaseAt(cycle: number, gA: number, gB: number, tt: number) {
  const x = ((tt % cycle) + cycle) % cycle
  if (x < gA) return { A: 'g', B: 'r', left: gA - x }
  if (x < gA + LOST_HALF) return { A: 'y', B: 'r', left: gA + LOST_HALF - x }
  if (x < gA + LOST_HALF + gB) return { A: 'r', B: 'g', left: gA + LOST_HALF + gB - x }
  return { A: 'r', B: 'y', left: cycle - x }
}
const LIGHT: Record<string, string> = { g: '#34d399', y: '#fbbf24', r: '#f87171' }

function JunctionCard({ j, clock }: { j: Junction; clock: number }) {
  const C = j.adaptive.cycle_s, [gA, gB] = j.adaptive.green_s
  const st = phaseAt(C, gA, gB, clock)
  const good = j.delay_change_pct <= 0
  const R = 46, circ = 2 * Math.PI * R
  const segs = [{ v: gA, c: '#34d399' }, { v: LOST_HALF, c: '#fbbf24' }, { v: gB, c: '#38bdf8' }, { v: C - gA - gB - LOST_HALF, c: '#fbbf24' }]
  let acc = 0
  const ang = ((((clock % C) + C) % C) / C) * 360
  const maxQ = Math.max(...j.current_vph, ...j.predicted_vph, 1)
  const ph = j.approaches.map((a, i) => ((a || '').toUpperCase().startsWith('N') || (a || '').toUpperCase().startsWith('S') ? 0 : (a || '').toUpperCase().startsWith('E') || (a || '').toUpperCase().startsWith('W') ? 1 : i % 2))
  return (
    <div className="card p-4">
      <div className="flex items-start justify-between gap-2">
        <div><div className="font-[family-name:var(--font-display)] text-[15px] font-semibold text-white">{j.junction}</div><div className="text-[11.5px] text-ink-400">{j.zone}{j.assumed_four_way ? ' · one detector, assumed four-way' : ''}</div></div>
        <Badge tone={good ? 'good' : 'bad'}>{j.delay_change_pct > 0 ? '+' : ''}{j.delay_change_pct}% delay</Badge>
      </div>
      <div className="mt-3 flex items-center gap-4">
        <svg viewBox="0 0 120 120" className="w-[118px] shrink-0">
          <g transform="rotate(-90 60 60)">
            {segs.map((sg, i) => { const len = (sg.v / C) * circ; const el = <circle key={i} cx={60} cy={60} r={R} fill="none" stroke={sg.c} strokeWidth={11} strokeDasharray={`${Math.max(len - 1.5, 0)} ${circ}`} strokeDashoffset={-acc} opacity={0.85} />; acc += len; return el })}
          </g>
          <line x1={60} y1={60} x2={60 + 40 * Math.sin((ang * Math.PI) / 180)} y2={60 - 40 * Math.cos((ang * Math.PI) / 180)} stroke="#fff" strokeWidth={2.2} strokeLinecap="round" />
          <circle cx={60} cy={60} r={4} fill="#fff" />
          <text x={60} y={82} textAnchor="middle" fill="#cdd5f3" fontSize={11} fontWeight={700} className="num">{C}s</text>
        </svg>
        <div className="flex-1 space-y-1.5">
          {(['A', 'B'] as const).map((k) => (
            <div key={k} className="flex items-center gap-2 rounded-lg bg-black/30 px-2 py-1.5 ring-1 ring-white/5">
              <div className="flex flex-col gap-0.5 rounded-md bg-black/60 p-1">{['r', 'y', 'g'].map((c) => <span key={c} className="h-2.5 w-2.5 rounded-full" style={{ background: st[k] === c ? LIGHT[c] : '#ffffff14', boxShadow: st[k] === c ? `0 0 10px ${LIGHT[c]}` : undefined }} />)}</div>
              <div className="text-[12px]"><div className="font-semibold text-white">{k === 'A' ? 'N / S' : 'E / W'} <span className="num font-normal text-ink-400">{k === 'A' ? gA : gB}s green</span></div><div className="num text-[11px] text-ink-400">{st[k] === 'g' ? `${Math.ceil(st.left)}s left` : st[k] === 'y' ? 'clearing' : 'stop'}</div></div>
            </div>
          ))}
          <div className="text-[11px] text-ink-400">fixed plan: {j.fixed.cycle_s}s · {j.fixed.green_s[0]}/{j.fixed.green_s[1]}s</div>
        </div>
      </div>
      <div className="mt-3 space-y-1">
        {j.approaches.map((a, i) => (
          <div key={i} className="flex items-center gap-2 text-[11.5px]">
            <span className="w-6 font-semibold" style={{ color: ph[i] === 0 ? '#34d399' : '#38bdf8' }}>{a || `A${i + 1}`}</span>
            <div className="relative h-2 flex-1 rounded-full bg-white/5">
              <div className="absolute inset-y-0 left-0 rounded-full bg-white/25" style={{ width: `${(100 * j.current_vph[i]) / maxQ}%` }} />
              <div className="absolute -top-0.5 h-3 w-1 rounded bg-sky-300" style={{ left: `calc(${(100 * j.predicted_vph[i]) / maxQ}% - 2px)` }} />
            </div>
            <span className="num w-24 text-right text-ink-300">{j.current_vph[i]} → <span className="text-white">{j.predicted_vph[i]}</span>/h</span>
          </div>
        ))}
      </div>
      <div className="mt-3 flex justify-between border-t border-white/5 pt-2 text-[12px]"><span className="text-ink-400">Avg delay / vehicle</span><span className="num"><b className="text-emerald-300">{j.adaptive.delay_s}s</b> <span className="text-ink-400">vs {j.fixed.delay_s}s fixed</span></span></div>
    </div>
  )
}
