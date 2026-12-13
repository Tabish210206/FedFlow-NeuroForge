import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle, FastForward, Pause, Play, Radio } from 'lucide-react'
import { Area, ComposedChart, CartesianGrid, Legend, Line, ReferenceArea, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis, Scatter } from 'recharts'
import { Badge, Button, Card } from '../ui'
import { congestionColor, congestionLabel } from '../ui'
import { api, fmt, peakStep, zc, type Series, type Twin } from './api'
import { usePilot } from './store'
import { SensorMap } from './SensorMap'
import { tooltipStyle } from './charts'

export function useTwin(city: string, trained: boolean, initial: number | null = null) {
  const [t, setT] = useState<number | null>(initial)
  const [twin, setTwin] = useState<Twin | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const busy = useRef(false), want = useRef<number | null | undefined>(undefined)
  const load = useCallback(async (tt: number | null) => {
    want.current = tt
    if (busy.current) return
    busy.current = true
    try {
      while (want.current !== undefined) {
        const q = want.current; want.current = undefined
        const d = await api<Twin>(`/cities/${city}/twin${q != null ? `?t=${q}` : ''}`)
        setTwin(d); setErr(null)
      }
    } catch (e) { setErr((e as Error).message) } finally { busy.current = false }
  }, [city])
  useEffect(() => { if (trained) load(t) }, [t, trained, load])
  return { t, setT, twin, err }
}

const tlabel = (start: string | null | undefined, step: number, interval: number) => {
  if (!start) return String(step)
  const d = new Date(new Date(start.replace(' ', 'T')).getTime() + step * interval * 60000)
  return `${['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'][d.getDay()]} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}

export function TwinStep() {
  const p = usePilot()
  const s = p.sum!
  const trained = !!s.trained?.length
  const { setT, twin, err } = useTwin(p.city, trained, peakStep(s))
  const [h, setH] = useState<number>(2)            // -1 = observed now, else horizon index
  const [playing, setPlaying] = useState(false)
  const [sensor, setSensor] = useState<string | null>(null)
  const [series, setSeries] = useState<Series | null>(null)
  const sens = s.sensor_table!, names = s.zones!.map((z) => z.name)
  const start = s.report?.start, iv = s.interval_min ?? 5, spd = 1440 / iv

  useEffect(() => {
    if (!playing || !twin) return
    const id = setInterval(() => setT((v) => { const cur = v ?? twin.t; const nx = cur + Math.max(1, Math.round(15 / iv)); if (nx >= twin.max_t) { setPlaying(false); return twin.max_t } return nx }), 450)
    return () => clearInterval(id)
  }, [playing, twin, iv, setT])

  const sel = sensor ?? twin?.nodes[0]?.id ?? null
  const tt = twin?.t
  const hs = h < 0 ? 0 : h
  useEffect(() => {
    if (!twin || !sel || tt == null) return
    const t0 = Math.max(twin.min_t, Math.min(tt - Math.round(spd * 1.5), twin.max_t - 3 * spd)), t1 = Math.min(twin.max_t, t0 + 3 * spd)
    const id = setTimeout(() => api<Series>(`/cities/${p.city}/series?sensor=${encodeURIComponent(sel)}&h=${hs}&t0=${t0}&t1=${t1}`).then(setSeries).catch(() => setSeries(null)), playing ? 0 : 150)
    return () => clearTimeout(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sel, hs, Math.floor((tt ?? 0) / (spd / 4)), twin?.max_t, p.city])

  const val = useCallback((i: number) => { const n = twin?.nodes[i]; if (!n) return null; return h < 0 ? n.index_now : n.forecast_ok ? n.index_h[h] : null }, [twin, h])
  const zoneRows = useMemo(() => {
    if (!twin) return []
    return names.map((nm, z) => {
      const ns = twin.nodes.filter((n) => n.zone === z)
      const avg = (xs: (number | null)[]) => { const v = xs.filter((x): x is number => x != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0 }
      return { nm, z, now: avg(ns.map((n) => n.index_now)), f: avg(ns.map((n) => (n.forecast_ok ? n.index_h[hs] : null))) }
    })
  }, [twin, names, hs])
  const warnings = useMemo(() => !twin ? [] : twin.nodes.map((n, i) => ({ n, i, now: n.index_now ?? 0, f: n.forecast_ok ? n.index_h[hs] : 0 }))
    .filter((x) => x.f >= 0.95 && x.f > x.now + 0.05).sort((a, b) => b.f - a.f).slice(0, 6), [twin, hs])

  if (!trained) return <Card title="Train a model first" subtitle="The digital twin shows forecasts from the federated global model, so it needs a completed training run (step 3)." />
  if (!twin) return <Card title="Loading the digital twin…">{err && <p className="text-red-300">{err}</p>}</Card>

  const node = twin.nodes.find((n) => n.id === sel) ?? twin.nodes[0]
  const idxNow = twin.nodes.map((n) => n.index_now).filter((v): v is number => v != null)
  const netNow = idxNow.reduce((a, b) => a + b, 0) / Math.max(idxNow.length, 1)
  const idxF = twin.nodes.filter((n) => n.forecast_ok).map((n) => n.index_h[hs])
  const netF = idxF.reduce((a, b) => a + b, 0) / Math.max(idxF.length, 1)
  const severeNow = idxNow.filter((v) => v >= 0.95).length, severeF = idxF.filter((v) => v >= 0.95).length
  const span = twin.max_t - twin.min_t
  const seg = (a: number, b: number) => `${(100 * (a - twin.min_t)) / span}% ${(100 * (b - twin.min_t)) / span}%`
  const chart = series ? series.t.map((x, i) => ({ t: x + (Number(series.horizon.replace(/\D/g, '')) / iv) - 1, lab: tlabel(start, x, iv), obs: series.observed[i], pred: series.predicted[i] })) : []
  const fan = node ? [{ t: twin.t - 1, f: node.observed }, ...twin.horizons.map((_, k) => ({ t: twin.t + [1, 3, 6, 12][k] - 1, f: node.forecast[k], truth: node.truth[k] }))] : []

  return (
    <div className="space-y-5">
      <Card title={<span className="flex items-center gap-2">Smart traffic digital twin {twin.mode === 'live_latest' ? <Badge tone="violet"><Radio size={11} /> LATEST · forecast beyond the last reading</Badge> : <Badge tone="warn">HISTORICAL REPLAY · {twin.phase}</Badge>}</span>}
        subtitle="Each node is a detector, coloured by flow relative to its own normal peak (95th percentile in training). In replay the model sees only data before the cursor.">
        <div className="flex flex-wrap items-center gap-3">
          <Button variant="ghost" onClick={() => { if (!playing && twin.t >= twin.max_t) setT(twin.t_val + 12); setPlaying((v) => !v) }}>{playing ? <Pause size={15} /> : <Play size={15} />}{playing ? 'Pause' : 'Replay'}</Button>
          <Button variant="ghost" onClick={() => { setPlaying(false); setT(null) }}><FastForward size={15} /> Latest</Button>
          <div className="num rounded-lg bg-white/5 px-3 py-1.5 text-[14px] text-sky-300 ring-1 ring-white/10">{twin.time.slice(0, 16)}</div>
          <div className="ml-auto inline-flex rounded-xl bg-white/5 p-1 ring-1 ring-white/10">
            {[{ v: -1, l: 'Now' }, ...twin.horizons.map((x, i) => ({ v: i, l: x }))].map((o) => <button key={o.v} onClick={() => setH(o.v)} className={`rounded-lg px-3 py-1 text-[12px] font-medium ${h === o.v ? 'bg-sky-500 text-ink-950' : 'text-ink-300 hover:text-white'}`}>{o.l}</button>)}
          </div>
        </div>
        <div className="mt-4">
          <div className="relative h-2 rounded-full" style={{ background: `linear-gradient(90deg, #38bdf855 ${seg(twin.min_t, twin.t_train)}, #a78bfa55 ${seg(twin.t_train, twin.t_val)}, #34d39966 ${seg(twin.t_val, twin.max_t)})` }} />
          <input type="range" min={twin.min_t} max={twin.max_t} value={twin.t} onChange={(e) => { setPlaying(false); setT(Number(e.target.value)) }} className="-mt-2 block w-full" />
          <div className="flex justify-between text-[10.5px] text-ink-400"><span>training</span><span>validation</span><span>test (held out) → latest</span></div>
        </div>
      </Card>

      <div className="grid gap-5 xl:grid-cols-[1fr_400px]">
        <Card title={h < 0 ? 'Observed congestion now' : `Predicted congestion at ${twin.horizons[h]}`} subtitle="Click a detector to follow it below.">
          <SensorMap sensors={sens} geo={s.map} zoneNames={names} height={640} selected={sel} onSelect={setSensor}
            fill={(i) => { const v = val(i); return v == null ? '#334155' : congestionColor(v) }} pulse={(i) => (val(i) ?? 0) >= 1.05}
            size={(i) => 5 + Math.min(5, 4 * (val(i) ?? 0))} flowSpeed={1.6 - Math.min(1.2, netNow)}
            tooltip={(i) => { const n = twin.nodes[i]; return (<div className="text-ink-300">Now <span className="num text-white">{n.observed ?? '–'}</span> ({n.index_now != null ? congestionLabel(n.index_now) : 'no data'}) · {twin.horizons[hs]} <span className="num text-white">{n.forecast[hs]}</span> ({congestionLabel(n.index_h[hs])}){n.truth[hs] != null && <> · actual <span className="num text-white">{n.truth[hs]}</span></>}</div>) }} />
          <div className="mt-2 flex flex-wrap gap-3 text-[11px] text-ink-400">{[0.4, 0.7, 0.9, 1.0, 1.1].map((r) => <span key={r} className="inline-flex items-center gap-1"><i className="h-2.5 w-2.5 rounded-full" style={{ background: congestionColor(r) }} />{congestionLabel(r)}</span>)}<span>· {twin.legend.index}</span></div>
        </Card>
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-3">
            <div className="card p-4"><div className="label">Network load now</div><div className="num mt-1 text-[26px] font-semibold" style={{ color: congestionColor(netNow) }}>{Math.round(netNow * 100)}%</div><div className="text-[11.5px] text-ink-400">{congestionLabel(netNow)} · {severeNow} heavy+</div></div>
            <div className="card p-4"><div className="label">In {twin.horizons[hs]}</div><div className="num mt-1 text-[26px] font-semibold" style={{ color: congestionColor(netF) }}>{Math.round(netF * 100)}%</div><div className="text-[11.5px] text-ink-400">{netF > netNow ? '▲ rising' : '▼ easing'} · {severeF} heavy+</div></div>
          </div>
          <Card title="Zones: now → predicted" subtitle={`Average load relative to normal peak, at ${twin.horizons[hs]}.`}>
            <div className="space-y-2.5">
              {zoneRows.map((r) => (
                <div key={r.z} className="text-[12px]">
                  <div className="mb-1 flex justify-between"><span className="inline-flex items-center gap-1.5 text-ink-200"><i className="h-2 w-2 rounded-full" style={{ background: zc(r.z) }} />{r.nm}</span><span className="num text-ink-300">{Math.round(r.now * 100)}% → <span style={{ color: congestionColor(r.f) }}>{Math.round(r.f * 100)}%</span></span></div>
                  <div className="relative h-2.5 rounded-full bg-white/5">
                    <div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${Math.min(100, r.f * 80)}%`, background: congestionColor(r.f), opacity: 0.35, transition: 'width .4s' }} />
                    <div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${Math.min(100, r.now * 80)}%`, background: congestionColor(r.now), transition: 'width .4s' }} />
                  </div>
                </div>
              ))}
            </div>
          </Card>
          <Card title={<span className="flex items-center gap-2"><AlertTriangle size={15} className="text-amber-300" /> Early warnings</span>} subtitle={`Detectors predicted to reach heavy traffic by ${twin.horizons[hs]} that are not there yet.`}>
            {warnings.length === 0 ? <p className="text-[12.5px] text-ink-400">No build-up predicted at this horizon.</p> : (
              <ul className="space-y-1.5">{warnings.map((w) => (
                <li key={w.n.id}><button onClick={() => setSensor(w.n.id)} className="flex w-full items-center justify-between rounded-lg bg-white/[0.03] px-3 py-1.5 text-left text-[12px] ring-1 ring-white/5 hover:bg-white/[0.06]">
                  <span className="text-white">{w.n.id} <span className="text-ink-400">· {names[w.n.zone]}</span></span>
                  <span className="num text-ink-300">{Math.round(w.now * 100)}% → <span style={{ color: congestionColor(w.f) }}>{Math.round(w.f * 100)}%</span></span>
                </button></li>))}</ul>
            )}
          </Card>
        </div>
      </div>

      <div className="grid gap-5 xl:grid-cols-[1.6fr_1fr]">
        <Card title={`${node?.id} · observed vs predicted ${series?.horizon ?? ''} ahead`} subtitle="Three days around the cursor. Each predicted point was made one horizon earlier, using only data before then.">
          <div className="h-72">
            <ResponsiveContainer>
              <ComposedChart data={chart} margin={{ left: -8, right: 10, top: 20 }}>
                <defs><linearGradient id="tw-obs" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor="#e2e8f0" stopOpacity={0.18} /><stop offset="1" stopColor="#e2e8f0" stopOpacity={0} /></linearGradient></defs>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="t" type="number" domain={['dataMin', 'dataMax']} tickFormatter={(v) => tlabel(start, v, iv)} tickLine={false} axisLine={false} tickCount={7} />
                <YAxis tickLine={false} axisLine={false} width={40} />
                <Tooltip contentStyle={tooltipStyle} labelFormatter={(v) => tlabel(start, Number(v), iv)} formatter={(v) => fmt(Number(v), 1)} />
                <Legend />
                {chart.length > 0 && twin.t_val > chart[0].t && <ReferenceArea x1={chart[0].t} x2={Math.min(twin.t_val, chart[chart.length - 1].t)} fill="#ffffff" fillOpacity={0.03} />}
                <Area isAnimationActive={false} dataKey="obs" name="Observed" stroke="#e2e8f0" strokeWidth={1.6} fill="url(#tw-obs)" connectNulls={false} dot={false} />
                <Line isAnimationActive={false} dataKey="pred" name={`Predicted (${series?.horizon ?? ''} earlier)`} stroke="#38bdf8" strokeWidth={2} dot={false} strokeDasharray="5 3" connectNulls={false} />
                <ReferenceLine x={twin.t} stroke="#fbbf24" strokeWidth={1.5} label={{ value: 'cursor', fill: '#fbbf24', fontSize: 10, position: 'top' }} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="Forecast from the cursor" subtitle={`What the model expects at ${node?.id} for the next hour, and what actually happened (when known).`}>
          <div className="h-60">
            <ResponsiveContainer>
              <ComposedChart data={fan} margin={{ left: -8, right: 12, top: 10 }}>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="t" type="number" domain={['dataMin', 'dataMax']} tickFormatter={(v) => `+${Math.round((v - twin.t + 1) * iv)}m`} tickLine={false} axisLine={false} />
                <YAxis tickLine={false} axisLine={false} width={40} domain={[0, 'auto']} />
                <Tooltip contentStyle={tooltipStyle} labelFormatter={(v) => `+${Math.round((Number(v) - twin.t + 1) * iv)} min`} formatter={(v) => fmt(Number(v), 1)} />
                <Legend />
                <Line isAnimationActive={false} dataKey="f" name="Forecast" stroke="#38bdf8" strokeWidth={2.5} dot={{ r: 4, fill: '#38bdf8' }} />
                <Scatter isAnimationActive={false} dataKey="truth" name="Actual" fill="#fbbf24" />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <div className="grid grid-cols-4 gap-2 text-center text-[11.5px]">
            {twin.horizons.map((hz, k) => <div key={hz} className="rounded-lg bg-white/[0.03] py-1.5 ring-1 ring-white/5"><div className="text-ink-400">{hz}</div><div className="num text-white">{node?.forecast[k]}</div><div className="num text-[10.5px] text-ink-400">{node?.truth[k] != null ? `actual ${node?.truth[k]}` : 'future'}</div></div>)}
          </div>
        </Card>
      </div>
    </div>
  )
}
