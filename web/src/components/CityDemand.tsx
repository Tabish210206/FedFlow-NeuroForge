import { useMemo, useState } from 'react'
import { Area, CartesianGrid, ComposedChart, Line, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { Assets } from '../engine/data'
import { STEPS_PER_DAY, stepLabel, timeFeats } from '../engine/data'
import { ZONE_COLORS, zoneName } from '../ui'

/** City-wide demand for the day of the cursor: observed flow stacked by zone, the rest of the day (dashed),
 *  a typical-day reference (mean of the other test days of the same type), and the federated model's
 *  next-hour forecast (sum of the per-sensor GRU forecasts). All from the PeMS08 test period. */
export function CityDemand({ a, t, fc, highlightZone }: { a: Assets; t: number; fc: (number[] | null)[]; highlightZone: number | null }) {
  const { test, network: net } = a
  const [mode, setMode] = useState<'zones' | 'total'>('zones')
  const nZ = net.zones.length

  // per-step totals (city and per zone), computed once
  const tot = useMemo(() => {
    const city = new Float64Array(test.steps)
    const zone = net.zones.map(() => new Float64Array(test.steps))
    for (const s of net.sensors) {
      const row = test.rows[s.id], z = zone[s.zone]
      for (let k = 0; k < test.steps; k++) { city[k] += row[k]; z[k] += row[k] }
    }
    return { city, zone }
  }, [test, net])

  const abs = test.t0 + t
  const dayStartAbs = abs - (abs % STEPS_PER_DAY)
  const weekend = timeFeats(abs).weekend

  // typical day: mean over the other complete test days of the same type (weekday / weekend)
  const typical = useMemo(() => {
    const sum = new Float64Array(STEPS_PER_DAY), n = new Float64Array(STEPS_PER_DAY)
    for (let k = 0; k < test.steps; k++) {
      const a2 = test.t0 + k
      if (a2 - (a2 % STEPS_PER_DAY) === dayStartAbs || timeFeats(a2).weekend !== weekend) continue
      sum[a2 % STEPS_PER_DAY] += tot.city[k]; n[a2 % STEPS_PER_DAY] += 1
    }
    return Array.from(sum, (v, i) => (n[i] ? v / n[i] : null))
  }, [test, tot, dayStartAbs, weekend])

  const nowK = t - 1
  const fcTotal = useMemo(() => {
    const ok = fc.filter((f): f is number[] => !!f)
    if (!ok.length) return null
    const scale = fc.length / ok.length
    return [0, 1, 2, 3].map((h) => ok.reduce((s, f) => s + f[h], 0) * scale)
  }, [fc])

  const data = useMemo(() => {
    const pts: Record<string, number | string | null>[] = []
    for (let i = 0; i < STEPS_PER_DAY; i += 2) {
      const k = dayStartAbs + i - test.t0
      if (k < 0 || k >= test.steps) continue
      const past = k <= nowK
      const row: Record<string, number | string | null> = { i, label: stepLabel(dayStartAbs + i, false), typical: typical[i], later: !past ? tot.city[k] : null, total: past ? tot.city[k] : null }
      for (let z = 0; z < nZ; z++) row[`z${z}`] = past ? tot.zone[z][k] : null
      pts.push(row)
    }
    if (fcTotal) {
      const base = nowK + test.t0 - dayStartAbs
      ;[[0, tot.city[nowK]], ...[1, 3, 6, 12].map((h, j) => [h, fcTotal[j]])].forEach(([h, v]) => {
        const i = base + h
        let p = pts.find((x) => x.i === i)
        if (!p && i < STEPS_PER_DAY) { p = { i, label: stepLabel(dayStartAbs + i, false) }; pts.push(p) }
        if (p) p.forecast = v
      })
      pts.sort((x, y) => Number(x.i) - Number(y.i))
    }
    return pts
  }, [dayStartAbs, test, nowK, typical, tot, nZ, fcTotal])

  const nowVal = tot.city[nowK], typNow = typical[nowK + test.t0 - dayStartAbs] ?? null
  const vsTyp = typNow ? (100 * (nowVal - typNow)) / typNow : null
  const f60 = fcTotal?.[3] ?? null
  const observed = data.filter((d) => d.total != null)
  const peak = observed.reduce<{ v: number; l: string; i: number } | null>((m, d) => (m && m.v >= Number(d.total) ? m : { v: Number(d.total), l: String(d.label), i: Number(d.i) }), null)
  const typPeak = typical.reduce<{ v: number; i: number }>((m, v, i) => (v != null && v > m.v ? { v, i } : m), { v: 0, i: 0 })
  const nowI = nowK + test.t0 - dayStartAbs
  const fmtK = (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(1)}k` : v.toFixed(0))

  return (
    <div>
      <div className="mb-3 grid grid-cols-2 gap-2 md:grid-cols-4">
        <Chip label="City flow now" value={fmtK(nowVal)} hint="vehicles / 5 min, all sensors" />
        <Chip label="vs typical" value={vsTyp == null ? '–' : `${vsTyp > 0 ? '+' : ''}${vsTyp.toFixed(1)}%`} tone={vsTyp == null ? '' : Math.abs(vsTyp) < 5 ? 'text-emerald-300' : vsTyp > 0 ? 'text-amber-300' : 'text-sky-300'} hint={`same time, other ${weekend ? 'weekend' : 'weekday'}s`} />
        <Chip label="In 60 min (forecast)" value={f60 == null ? '–' : fmtK(f60)} tone="text-sky-300" hint={f60 == null ? '' : `${f60 > nowVal ? '▲' : '▼'} ${Math.abs((100 * (f60 - nowVal)) / nowVal).toFixed(1)}% · federated GRU`} />
        <Chip label="Today's peak so far" value={peak ? fmtK(peak.v) : '–'} hint={peak ? `at ${peak.l} · typical peak ${stepLabel(typPeak.i, false)}` : ''} />
      </div>
      <div className="mb-2 flex items-center justify-between">
        <div className="flex flex-wrap gap-3 text-[11px] text-ink-400">
          {mode === 'zones' ? net.zones.map((z) => <span key={z.zone} className="inline-flex items-center gap-1" style={{ opacity: highlightZone == null || highlightZone === z.zone ? 1 : 0.35 }}><i className="h-2 w-2 rounded-sm" style={{ background: ZONE_COLORS[z.zone] }} />{zoneName(z.zone)}</span>)
            : <span className="inline-flex items-center gap-1"><i className="h-2 w-2 rounded-sm bg-sky-400" />Observed</span>}
          <span className="inline-flex items-center gap-1"><i className="h-0.5 w-3 border-t border-dashed border-slate-400" />rest of day</span>
          <span className="inline-flex items-center gap-1"><i className="h-0.5 w-3 bg-amber-300" />typical day</span>
          <span className="inline-flex items-center gap-1"><i className="h-2 w-2 rounded-full bg-white" />next-hour forecast</span>
        </div>
        <div className="inline-flex rounded-lg bg-white/5 p-0.5 text-[11px] ring-1 ring-white/10">
          {(['zones', 'total'] as const).map((m) => <button key={m} onClick={() => setMode(m)} className={`rounded-md px-2 py-0.5 ${mode === m ? 'bg-sky-500 text-ink-950' : 'text-ink-300'}`}>{m === 'zones' ? 'By zone' : 'Total'}</button>)}
        </div>
      </div>
      <div className="h-64">
        <ResponsiveContainer>
          <ComposedChart data={data} margin={{ left: 0, right: 10, top: 14, bottom: 0 }}>
            <defs>
              <linearGradient id="cd-tot" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor="#38bdf8" stopOpacity={0.55} /><stop offset="1" stopColor="#38bdf8" stopOpacity={0.02} /></linearGradient>
              {net.zones.map((z) => <linearGradient key={z.zone} id={`cd-z${z.zone}`} x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor={ZONE_COLORS[z.zone]} stopOpacity={0.85} /><stop offset="1" stopColor={ZONE_COLORS[z.zone]} stopOpacity={0.35} /></linearGradient>)}
            </defs>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="i" type="number" domain={[0, STEPS_PER_DAY - 1]} ticks={[0, 36, 72, 108, 144, 180, 216, 252]} tickFormatter={(i) => stepLabel(Number(i), false)} tickLine={false} axisLine={false} />
            <YAxis width={48} tickLine={false} axisLine={false} tickFormatter={(v) => fmtK(Number(v))} />
            <Tooltip contentStyle={{ background: '#0e1530', border: '1px solid #ffffff20', borderRadius: 10, fontSize: 12 }} labelFormatter={(i) => stepLabel(dayStartAbs + Number(i), false)}
              formatter={(v, n) => [Math.round(Number(v)).toLocaleString(), String(n)]} itemSorter={(x) => -Number(x.value)} />
            {mode === 'zones' ? net.zones.map((z) => (
              <Area key={z.zone} isAnimationActive={false} type="monotone" dataKey={`z${z.zone}`} name={zoneName(z.zone)} stackId="z" stroke={ZONE_COLORS[z.zone]} strokeWidth={0.8}
                fill={`url(#cd-z${z.zone})`} fillOpacity={highlightZone == null || highlightZone === z.zone ? 1 : 0.2} />
            )) : <Area isAnimationActive={false} type="monotone" dataKey="total" name="Observed" stroke="#38bdf8" strokeWidth={2} fill="url(#cd-tot)" />}
            <Line isAnimationActive={false} type="monotone" dataKey="later" name="Rest of day" stroke="#7a87b8" strokeDasharray="4 4" dot={false} strokeWidth={1.5} />
            <Line isAnimationActive={false} type="monotone" dataKey="typical" name="Typical day" stroke="#fcd34d" strokeOpacity={0.75} dot={false} strokeWidth={1.4} />
            <Line isAnimationActive={false} type="monotone" dataKey="forecast" name="Forecast" stroke="#ffffff" strokeWidth={2.5} dot={{ r: 3.5, fill: '#fff' }} connectNulls />
            <ReferenceLine x={nowI} stroke="#38bdf8" strokeWidth={1.5} label={{ value: `now ${stepLabel(abs, false)}`, fill: '#7dd3fc', fontSize: 11, position: 'top' }} />
            {peak && <ReferenceDot x={peak.i} y={peak.v} r={4} fill="#f472b6" stroke="#fff" label={{ value: 'peak', fill: '#f9a8d4', fontSize: 10, position: 'left' }} />}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

function Chip({ label, value, hint, tone = 'text-white' }: { label: string; value: string; hint?: string; tone?: string }) {
  return (
    <div className="rounded-xl bg-white/[0.03] px-3 py-2 ring-1 ring-white/5">
      <div className="label">{label}</div>
      <div className={`num mt-0.5 text-[19px] font-semibold ${tone}`}>{value}</div>
      {hint && <div className="truncate text-[11px] text-ink-400">{hint}</div>}
    </div>
  )
}
