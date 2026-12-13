import { useEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle, CheckCircle2, Download, FileSpreadsheet, FlaskConical, Trash2, UploadCloud, XCircle, Sparkles } from 'lucide-react'
import { Area, AreaChart, Bar as RBar, BarChart, CartesianGrid, Cell, Legend, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis, ComposedChart } from 'recharts'
import { Badge, Button, Card } from '../ui'
import { api, url, type Quality, type Report, type Sample, type Summary, type Upload, type Validation } from './api'
import { usePilot } from './store'
import { Gauge, Heatmap, demandColor, missingColor, tooltipStyle } from './charts'

const SPLIT_COL: Record<string, string> = { train: '#38bdf8', val: '#a78bfa', test: '#34d399' }

export function DataStep() {
  const p = usePilot()
  const s = p.sum
  const [samples, setSamples] = useState<Sample[]>([])
  const [drag, setDrag] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)
  useEffect(() => { api<Sample[]>('/samples').then(setSamples).catch(() => setSamples([])) }, [])

  if (s?.kind === 'benchmark') return (
    <div className="space-y-5">
      <Card title="USA benchmark · PeMS08" subtitle="Real traffic from 170 California loop detectors (Jul–Aug 2016). Read-only. Same federated engine as the India Pilot.">
        {p.quality && s.report && <QualityDashboard q={p.quality} r={s.report} built />}
      </Card>
    </div>
  )

  const onFile = (f: File | undefined) => {
    if (!f) return
    p.run(async () => {
      const fd = new FormData(); fd.append('file', f)
      const u = await api<Upload>(`/cities/${p.city}/upload`, { method: 'POST', body: fd })
      p.setUpload(u); p.setCfg(u.suggested); p.setValidation(null)
    }, `Uploading and reading ${f.name} (${(f.size / 1e6).toFixed(1)} MB)…`)
  }
  const loadSample = (name: string) => p.run(async () => {
    const u = await api<Upload>(`/cities/${p.city}/sample/${name}`, { method: 'POST' })
    p.setUpload(u); p.setCfg(u.suggested); p.setValidation(null)
  }, `Reading ${name}…`)
  const demo = () => p.run(async () => {
    const r = await api<Summary>(`/cities/${p.city}/demo`, { method: 'POST' })
    p.setUpload(null); p.setValidation(null); p.setSum(r)
  }, 'Generating synthetic demonstration data…')
  const clear = () => p.run(async () => {
    const r = await api<Summary>(`/cities/${p.city}/data`, { method: 'DELETE' })
    p.setUpload(null); p.setValidation(null); p.setSum(r)
  })

  return (
    <div className="space-y-5">
      <div className="grid gap-5 xl:grid-cols-[1.25fr_1fr]">
        <Card title="Bring your city's data" subtitle="Upload a traffic CSV. It is validated, cleaned on a fixed time grid, split chronologically and divided into federated clients. Nothing is repaired silently.">
          <div onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); onFile(e.dataTransfer.files[0]) }}
            onClick={() => fileRef.current?.click()}
            className={`group flex cursor-pointer flex-col items-center justify-center gap-2 rounded-2xl border-2 border-dashed px-6 py-9 text-center transition ${drag ? 'border-sky-400 bg-sky-400/10' : 'border-white/15 bg-white/[0.02] hover:border-sky-400/60 hover:bg-sky-400/5'}`}>
            <UploadCloud size={34} className="text-sky-300 transition group-hover:scale-110" />
            <div className="text-[14px] font-semibold text-white">Drop a CSV here or click to choose</div>
            <div className="text-[12px] text-ink-400">Long format (timestamp, sensor, flow …) or wide format (timestamp + one column per sensor) · up to 40 MB</div>
            <input ref={fileRef} type="file" accept=".csv,text/csv" hidden onChange={(e) => onFile(e.target.files?.[0])} />
          </div>
          <div className="mt-4 flex flex-wrap items-center gap-2">
            <Button variant="ghost" onClick={demo} disabled={s?.provenance === 'uploaded'}><FlaskConical size={15} /> Generate synthetic demo</Button>
            <Button variant="danger" onClick={clear} disabled={!s?.has_raw}><Trash2 size={15} /> Clear data</Button>
            <span className="ml-auto text-[12px] text-ink-400">Templates: <a className="text-sky-300 hover:underline" href={url('/templates/long_full')}>long</a> · <a className="text-sky-300 hover:underline" href={url('/templates/wide')}>wide</a></span>
          </div>
          {p.busy && <div className="mt-3 flex items-center gap-2 rounded-xl bg-sky-400/10 px-3 py-2 text-[12.5px] text-sky-200 ring-1 ring-sky-400/20"><span className="h-3 w-3 animate-spin rounded-full border-2 border-sky-300 border-t-transparent" />{p.busy}</div>}
        </Card>
        <Card title={<span className="flex items-center gap-2">Sample files <Badge tone="warn">synthetic</Badge></span>} subtitle="Shipped with FedFlow for the demo. Use one directly, or download it and upload it like any other file. They are not real Mumbai readings and are labelled as such everywhere.">
          <ul className="space-y-2.5">
            {samples.map((f) => (
              <li key={f.name} className="rounded-xl bg-white/[0.03] p-3 ring-1 ring-white/5">
                <div className="flex items-start gap-3">
                  <FileSpreadsheet size={18} className="mt-0.5 shrink-0 text-violet-300" />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[12.5px] font-semibold text-white">{f.name}</div>
                    <div className="text-[11.5px] leading-snug text-ink-400">{f.info} · {(f.bytes / 1e6).toFixed(1)} MB</div>
                  </div>
                </div>
                <div className="mt-2 flex gap-2">
                  <Button className="!px-3 !py-1 !text-[12px]" onClick={() => loadSample(f.name)} disabled={!!p.busy}><Sparkles size={13} /> Use this file</Button>
                  <a href={url(`/samples/${f.name}`)} download><Button variant="ghost" className="!px-3 !py-1 !text-[12px]"><Download size={13} /> Download</Button></a>
                </div>
              </li>
            ))}
            {!samples.length && <li className="text-[12.5px] text-ink-400">No sample files found. Run <code>python samples/make_samples.py</code> in <code>ml/</code>.</li>}
          </ul>
        </Card>
      </div>

      {p.upload && p.cfg && <Mapping />}
      {p.validation && <ValidationView v={p.validation} />}
      {s?.has_data && p.quality && s.report && !p.validation && (
        <Card title={<span className="flex items-center gap-2">Processed dataset <Badge tone="good">ready for training</Badge></span>} subtitle={`What the federated engine trains on · ${s.source}`}>
          <QualityDashboard q={p.quality} r={s.report} built />
        </Card>
      )}
    </div>
  )
}

function Mapping() {
  const p = usePilot()
  const up = p.upload!, c = p.cfg!
  const cols = up.preview.columns
  const set = (k: string, v: string | number | boolean) => { p.setCfg({ ...c, [k]: v }); p.setValidation(null) }
  const sel = (k: string, label: string, none = true) => (
    <label className="block text-[12px] text-ink-400">{label}
      <select className="mt-1 w-full" value={String(c[k] ?? '')} onChange={(e) => set(k, e.target.value)}>
        {none && <option value="">(none)</option>}
        {cols.map((x) => <option key={x} value={x}>{x}</option>)}
      </select>
    </label>
  )
  const num = (k: string, label: string, step = 1) => (
    <label className="block text-[12px] text-ink-400">{label}
      <input type="number" step={step} className="mt-1 w-full rounded-[10px] border border-white/10 bg-ink-800 px-2.5 py-1.5 text-[13px] text-ink-200" value={Number(c[k] ?? 0)} onChange={(e) => set(k, Number(e.target.value))} />
    </label>
  )
  const validate = () => p.run(async () => {
    const v = await api<Validation>(`/cities/${p.city}/validate`, { json: { config: c } })
    p.setValidation(v)
  }, 'Validating: parsing timestamps, building the time grid, checking every sensor…')
  const build = () => p.run(async () => {
    const s = await api<Summary>(`/cities/${p.city}/build`, { json: { config: c } })
    p.setUpload(null); p.setValidation(null); p.setSum(s)
  }, 'Preprocessing and creating federated clients…')
  return (
    <Card title="Column mapping" subtitle={`${up.preview.rows.toLocaleString()} rows read from ${up.source}. Suggested mapping below; change anything that is wrong, then validate.`}
      right={<div className="flex gap-2"><Button variant="ghost" onClick={validate} disabled={!!p.busy}>Validate</Button><Button onClick={build} disabled={!p.validation?.report.ok || !!p.busy}>Build workspace</Button></div>}>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-6">
        <label className="block text-[12px] text-ink-400">Format
          <select className="mt-1 w-full" value={String(c.format)} onChange={(e) => set('format', e.target.value)}><option value="long">Long</option><option value="wide">Wide</option></select>
        </label>
        {sel('timestamp_col', 'Timestamp', false)}
        {c.format === 'long' && sel('sensor_col', 'Sensor / detector id')}
        {c.format === 'long' && sel('flow_col', 'Flow / count')}
        {sel('zone_col', 'Zone / agency (client)')}
        {c.format === 'long' && sel('junction_col', 'Junction')}
        {c.format === 'long' && sel('approach_col', 'Approach N/S/E/W')}
        {sel('lat_col', 'Latitude')}
        {sel('lon_col', 'Longitude')}
        <label className="block text-[12px] text-ink-400">Date order
          <select className="mt-1 w-full" value={c.dayfirst ? '1' : '0'} onChange={(e) => set('dayfirst', e.target.value === '1')}><option value="1">Day first (31/12/2025)</option><option value="0">Month first (12/31/2025)</option></select>
        </label>
        {num('interval_min', 'Interval min (0 = detect)')}
        {num('resample_to_min', 'Resample to min (0 = keep)')}
        {num('max_gap_steps', 'Interpolate gaps ≤ steps')}
        {num('train_frac', 'Train share', 0.05)}
        {num('val_frac', 'Validation share', 0.05)}
        {num('zones_k', 'Auto zones (if no column)')}
      </div>
      <p className="mt-2 text-[11.5px] text-ink-400">ISO dates (2025-08-04) are always read as year-month-day; the date order applies to other formats.</p>
      <div className="mt-4 max-h-56 overflow-auto rounded-xl ring-1 ring-white/5">
        <table className="w-full text-[12px]">
          <thead className="sticky top-0 bg-ink-850"><tr>{cols.map((x) => {
            const role = Object.entries(c).find(([k, v]) => k.endsWith('_col') && v === x)?.[0]?.replace('_col', '')
            return <th key={x} className="px-2 py-1.5 text-left font-semibold text-ink-300">{x}{role && <span className="ml-1 rounded bg-sky-400/15 px-1 text-[10px] text-sky-300">{role}</span>}</th>
          })}</tr></thead>
          <tbody>{up.preview.head.map((r, i) => <tr key={i} className="border-t border-white/5">{r.map((x, j) => <td key={j} className="num px-2 py-1 text-ink-200">{String(x ?? '')}</td>)}</tr>)}</tbody>
        </table>
      </div>
    </Card>
  )
}

function ValidationView({ v }: { v: Validation }) {
  const r = v.report
  return (
    <Card title={<span className="flex items-center gap-2">Validation report {r.ok ? <Badge tone="good"><CheckCircle2 size={12} /> passed</Badge> : <Badge tone="bad"><XCircle size={12} /> blocked</Badge>}</span>}
      subtitle="Every check that ran, with what it found. Press “Build workspace” above when it passes.">
      <div className="mb-4 grid gap-2 md:grid-cols-2">
        {r.errors.map((e) => <div key={e} className="flex gap-2 rounded-xl bg-red-500/10 px-3 py-2 text-[12.5px] text-red-200 ring-1 ring-red-400/20"><XCircle size={15} className="mt-0.5 shrink-0" />{e}</div>)}
        {r.warnings.map((w) => <div key={w} className="flex gap-2 rounded-xl bg-amber-400/[0.07] px-3 py-2 text-[12.5px] text-amber-100 ring-1 ring-amber-400/15"><AlertTriangle size={15} className="mt-0.5 shrink-0 text-amber-300" />{w}</div>)}
      </div>
      {v.quality && <QualityDashboard q={v.quality} r={r} />}
    </Card>
  )
}

function Kpi({ label, value, hint, tone = 'text-white' }: { label: string; value: string; hint?: string; tone?: string }) {
  return (
    <div className="rounded-xl bg-white/[0.03] p-3 ring-1 ring-white/5">
      <div className="label">{label}</div>
      <div className={`num mt-1 text-[21px] font-semibold ${tone}`}>{value}</div>
      {hint && <div className="mt-0.5 truncate text-[11.5px] text-ink-400">{hint}</div>}
    </div>
  )
}

export function QualityDashboard({ q, r, built = false }: { q: Quality; r: Report; built?: boolean }) {
  const [view, setView] = useState<'raw' | 'final'>('raw')
  const hours = Array.from({ length: 24 }, (_, h) => `${String(h).padStart(2, '0')}`)
  const heatVals = q.heat.values.flat().filter((v): v is number => v != null)
  const hLo = Math.min(...heatVals), hHi = Math.max(...heatVals)
  const prof = hours.map((h, i) => ({ h: `${h}:00`, weekday: q.profile.weekday[i], weekend: q.profile.weekend[i] }))
  const hist = q.hist.counts.map((n, i) => ({ x: `${q.hist.edges[i].toFixed(0)}`, n }))
  const anomalySet = new Set(q.anomalies.map((a) => a.day))
  const daily = q.daily.map((d) => ({ ...d, label: `${d.dow} ${d.day.slice(5)}`, anomaly: anomalySet.has(d.day) }))
  const cov = useMemo(() => [...q.sensors].sort((a, b) => a.raw_coverage - b.raw_coverage).slice(0, 14), [q])
  const g = q.grid
  const parts = [{ k: 'Observed', v: g.observed, c: '#34d399' }, { k: 'Interpolated', v: g.interpolated, c: '#fbbf24' }, { k: 'Still missing', v: g.missing, c: '#f87171' }]
  const anomMax = Math.max(...q.daily.map((d) => d.total), 1)

  return (
    <div className="space-y-5">
      <div className="grid gap-4 lg:grid-cols-[230px_1fr]">
        <div className="flex flex-col items-center justify-center rounded-2xl bg-gradient-to-b from-white/[0.04] to-transparent p-4 ring-1 ring-white/5">
          <Gauge value={q.score.value} label="Data quality score" sub={<span title={q.score.formula}>completeness {q.score.parts.completeness}% · history {q.score.parts.history}% · clean rows {q.score.parts.clean_rows}%</span>} />
        </div>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <Kpi label="Sensors" value={String(r.sensors)} hint={r.sensors_dropped?.length ? `${r.sensors_dropped.length} dropped (low coverage)` : 'all kept'} />
          <Kpi label="History" value={`${r.days} d`} hint={`${r.start?.slice(0, 10)} → ${r.end?.slice(0, 10)}`} />
          <Kpi label="Interval" value={`${r.interval_min} min`} hint={r.detected_interval_min ? `detected ${r.detected_interval_min} min` : 'fixed'} />
          <Kpi label="Missing after cleaning" value={`${r.missing_after_cleaning_pct}%`} tone={r.missing_after_cleaning_pct > 5 ? 'text-amber-300' : 'text-emerald-300'} hint={`${(r.interpolated ?? g.interpolated).toLocaleString()} interpolated`} />
          <Kpi label="Rows read" value={r.rows_read != null ? r.rows_read.toLocaleString() : `${g.cells.toLocaleString()} cells`} hint={r.rows_used != null ? `${r.rows_used.toLocaleString()} used` : 'benchmark grid'} />
          <Kpi label="Duplicates" value={(r.duplicates ?? 0).toLocaleString()} tone={r.duplicates ? 'text-amber-300' : 'text-white'} hint="combined, not dropped" />
          <Kpi label="Bad values" value={((r.bad_timestamps ?? 0) + (r.negative ?? 0) + (r.non_numeric ?? 0)).toLocaleString()} tone={(r.bad_timestamps ?? 0) + (r.negative ?? 0) + (r.non_numeric ?? 0) ? 'text-amber-300' : 'text-white'} hint={`${r.bad_timestamps ?? 0} timestamps · ${r.negative ?? 0} negative · ${r.non_numeric ?? 0} text`} />
          <Kpi label="Split" value={`${r.split.train_days}/${r.split.val_days}/${r.split.test_days}`} hint="train / val / test days" />
        </div>
      </div>

      <div className="grid gap-5 xl:grid-cols-[1fr_340px]">
        <div className="rounded-2xl bg-white/[0.02] p-4 ring-1 ring-white/5">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-[13.5px] font-semibold text-white">Data completeness · sensor × day</div>
              <div className="text-[11.5px] text-ink-400">{view === 'raw' ? 'Before interpolation: every gap in the file.' : 'After interpolating short gaps: what training sees. Windows touching red cells are excluded.'}{q.missing.shown < q.missing.total ? ` Worst ${q.missing.shown} of ${q.missing.total} sensors.` : ''}</div>
            </div>
            <div className="inline-flex rounded-lg bg-white/5 p-0.5 text-[11.5px] ring-1 ring-white/10">
              {(['raw', 'final'] as const).map((k) => <button key={k} onClick={() => setView(k)} className={`rounded-md px-2.5 py-1 ${view === k ? 'bg-sky-500 text-ink-950' : 'text-ink-300'}`}>{k === 'raw' ? 'As uploaded' : 'After cleaning'}</button>)}
            </div>
          </div>
          <Heatmap rows={q.missing.sensors} cols={q.missing.days.map((d) => d.slice(8))} values={view === 'raw' ? q.missing.raw : q.missing.final} color={missingColor}
            colEvery={Math.ceil(q.missing.days.length / 21)} colHeader={(c) => SPLIT_COL[q.missing.split[c]]} rowLabelWidth={150} maxCell={q.missing.sensors.length > 24 ? 12 : 18}
            cellTitle={(ri, ci) => `${q.missing.sensors[ri]} · ${q.missing.days[ci]} (${q.missing.split[ci]}): ${(view === 'raw' ? q.missing.raw : q.missing.final)[ri][ci]}% missing`} />
          <div className="mt-2 flex flex-wrap gap-3 text-[11px] text-ink-400">
            {[[0, 'complete'], [1, '< 2%'], [5, '2–10%'], [20, '10–50%'], [80, '> 50%']].map(([v, l]) => <span key={String(l)} className="inline-flex items-center gap-1"><i className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: missingColor(v as number) }} />{l}</span>)}
            <span className="ml-auto inline-flex gap-3">{Object.entries(SPLIT_COL).map(([k, c]) => <span key={k} className="inline-flex items-center gap-1"><i className="inline-block h-1.5 w-3 rounded-sm" style={{ background: c }} />{k}</span>)}</span>
          </div>
        </div>
        <div className="space-y-4">
          <div className="rounded-2xl bg-white/[0.02] p-4 ring-1 ring-white/5">
            <div className="text-[13.5px] font-semibold text-white">Where every reading went</div>
            <div className="mb-3 text-[11.5px] text-ink-400">{g.cells.toLocaleString()} cells on the {r.interval_min}-minute grid</div>
            <div className="flex h-4 overflow-hidden rounded-full ring-1 ring-white/10">
              {parts.map((x) => <div key={x.k} style={{ width: `${(100 * x.v) / Math.max(g.cells, 1)}%`, background: x.c }} title={`${x.k}: ${x.v.toLocaleString()}`} />)}
            </div>
            <div className="mt-3 space-y-1.5">
              {parts.map((x) => <div key={x.k} className="flex items-center justify-between text-[12px]"><span className="inline-flex items-center gap-2 text-ink-300"><i className="h-2.5 w-2.5 rounded-sm" style={{ background: x.c }} />{x.k}</span><span className="num text-white">{x.v.toLocaleString()} <span className="text-ink-400">({((100 * x.v) / Math.max(g.cells, 1)).toFixed(2)}%)</span></span></div>)}
            </div>
            {q.funnel && (
              <div className="mt-4 space-y-1.5 border-t border-white/5 pt-3">
                <div className="label mb-1">Row funnel</div>
                {q.funnel.map((f) => (
                  <div key={f.stage} className="text-[11.5px]">
                    <div className="flex justify-between text-ink-300"><span>{f.stage}</span><span className="num text-white">{f.n.toLocaleString()}</span></div>
                    <div className="mt-0.5 h-1.5 rounded-full bg-white/5"><div className="h-full rounded-full bg-gradient-to-r from-sky-400 to-violet-400" style={{ width: `${(100 * f.n) / Math.max(q.funnel![0].n, 1)}%` }} /></div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      <div className="grid gap-5 xl:grid-cols-2">
        <div className="rounded-2xl bg-white/[0.02] p-4 ring-1 ring-white/5">
          <div className="text-[13.5px] font-semibold text-white">Weekly rhythm · day × hour</div>
          <div className="mb-2 text-[11.5px] text-ink-400">Average {q.heat.unit}. Peaks show when the network is busiest.</div>
          <Heatmap rows={q.heat.dows} cols={hours} values={q.heat.values} color={(v) => demandColor(v, hLo, hHi)} colEvery={3} rowLabelWidth={40} height={190}
            cellTitle={(ri, ci) => `${q.heat.dows[ri]} ${hours[ci]}:00 · ${q.heat.values[ri][ci] ?? '–'}`} />
          <div className="mt-2 flex items-center gap-2 text-[11px] text-ink-400">low<div className="h-2 w-40 rounded-full" style={{ background: `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map((t) => demandColor(hLo + t * (hHi - hLo), hLo, hHi)).join(',')})` }} />high · {hLo.toFixed(0)}–{hHi.toFixed(0)}</div>
        </div>
        <div className="rounded-2xl bg-white/[0.02] p-4 ring-1 ring-white/5">
          <div className="text-[13.5px] font-semibold text-white">Average day: weekday vs weekend</div>
          <div className="mb-2 text-[11.5px] text-ink-400">Per-sensor mean flow by hour of day.</div>
          <div className="h-[210px]">
            <ResponsiveContainer>
              <AreaChart data={prof} margin={{ left: -8, right: 8, top: 6 }}>
                <defs>
                  <linearGradient id="dq-wd" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor="#38bdf8" stopOpacity={0.45} /><stop offset="1" stopColor="#38bdf8" stopOpacity={0} /></linearGradient>
                  <linearGradient id="dq-we" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor="#f472b6" stopOpacity={0.35} /><stop offset="1" stopColor="#f472b6" stopOpacity={0} /></linearGradient>
                </defs>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="h" interval={3} tickLine={false} axisLine={false} />
                <YAxis tickLine={false} axisLine={false} width={44} />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend />
                <Area isAnimationActive={false} type="monotone" dataKey="weekday" name="Weekday" stroke="#38bdf8" strokeWidth={2} fill="url(#dq-wd)" />
                <Area isAnimationActive={false} type="monotone" dataKey="weekend" name="Weekend" stroke="#f472b6" strokeWidth={2} fill="url(#dq-we)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="grid gap-5 xl:grid-cols-[1.4fr_1fr_1fr]">
        <div className="rounded-2xl bg-white/[0.02] p-4 ring-1 ring-white/5">
          <div className="flex items-center justify-between">
            <div className="text-[13.5px] font-semibold text-white">Daily network volume</div>
            <div className="flex gap-3 text-[11px] text-ink-400">{Object.entries(SPLIT_COL).map(([k, c]) => <span key={k} className="inline-flex items-center gap-1"><i className="h-2 w-2 rounded-sm" style={{ background: c }} />{k}</span>)}<span className="inline-flex items-center gap-1"><i className="h-2 w-2 rounded-sm bg-rose-400" />anomaly</span></div>
          </div>
          <div className="mb-1 text-[11.5px] text-ink-400">Chronological split. Days more than 12% away from the typical same-type day are flagged.</div>
          <div className="h-[200px]">
            <ResponsiveContainer>
              <ComposedChart data={daily} margin={{ left: -4, right: 6, top: 8 }}>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="label" tickLine={false} axisLine={false} interval={Math.ceil(daily.length / 8)} />
                <YAxis tickLine={false} axisLine={false} width={52} tickFormatter={(v) => (v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `${(v / 1e3).toFixed(0)}k` : v)} domain={[0, anomMax * 1.08]} />
                <Tooltip contentStyle={tooltipStyle} formatter={(v) => Number(v).toLocaleString()} />
                <RBar isAnimationActive={false} dataKey="total" name="Vehicles" radius={[3, 3, 0, 0]}>
                  {daily.map((d) => <Cell key={d.day} fill={d.anomaly ? '#fb7185' : SPLIT_COL[d.split]} fillOpacity={d.anomaly ? 1 : 0.8} />)}
                </RBar>
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          {q.anomalies.length > 0 && <div className="mt-2 flex flex-wrap gap-1.5">{q.anomalies.map((a) => <Badge key={a.day} tone="bad">{a.dow} {a.day}: {a.change_pct > 0 ? '+' : ''}{a.change_pct}% vs typical</Badge>)}</div>}
        </div>
        <div className="rounded-2xl bg-white/[0.02] p-4 ring-1 ring-white/5">
          <div className="text-[13.5px] font-semibold text-white">Distribution of readings</div>
          <div className="mb-1 text-[11.5px] text-ink-400">median {q.hist.p50} · p95 {q.hist.p95} · max {q.hist.max} · {q.hist.zeros_pct}% zeros</div>
          <div className="h-[200px]">
            <ResponsiveContainer>
              <BarChart data={hist} margin={{ left: -14, right: 4, top: 8 }} barCategoryGap={1}>
                <defs><linearGradient id="dq-h" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor="#a78bfa" /><stop offset="1" stopColor="#38bdf8" /></linearGradient></defs>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="x" tickLine={false} axisLine={false} interval={5} />
                <YAxis tickLine={false} axisLine={false} width={44} tickFormatter={(v) => (v >= 1e3 ? `${(v / 1e3).toFixed(0)}k` : v)} />
                <Tooltip contentStyle={tooltipStyle} labelFormatter={(l) => `flow ≥ ${l}`} />
                {q.hist.p95 != null && <ReferenceLine x={hist.reduce((b, h) => (Number(h.x) <= (q.hist.p95 ?? 0) ? h.x : b), hist[0]?.x)} stroke="#fbbf24" strokeDasharray="3 3" label={{ value: 'p95', fill: '#fbbf24', fontSize: 10, position: 'top' }} />}
                <RBar isAnimationActive={false} dataKey="n" name="Readings" fill="url(#dq-h)" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="rounded-2xl bg-white/[0.02] p-4 ring-1 ring-white/5">
          <div className="text-[13.5px] font-semibold text-white">Lowest-coverage sensors</div>
          <div className="mb-2 text-[11.5px] text-ink-400">Readings present in the file (bar) and after cleaning (tick). Under 50% is dropped.</div>
          <div className="space-y-1.5">
            {cov.map((x) => (
              <div key={x.id} className="flex items-center gap-2 text-[11.5px]">
                <span className="w-28 shrink-0 truncate text-ink-300" title={x.id}>{x.id}</span>
                <div className="relative h-2.5 flex-1 rounded-full bg-white/5">
                  <div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${x.raw_coverage}%`, background: x.raw_coverage < 90 ? '#fb923c' : x.raw_coverage < 99 ? '#a3e635' : '#34d399' }} />
                  <div className="absolute -top-0.5 h-3.5 w-0.5 rounded bg-white" style={{ left: `${x.coverage}%` }} />
                </div>
                <span className="num w-12 shrink-0 text-right text-white">{x.raw_coverage}%</span>
              </div>
            ))}
          </div>
        </div>
      </div>
      {built && <p className="text-[11.5px] text-ink-400">Quality score formula: {q.score.formula}. It summarises the checks above; it is not a measure of forecast accuracy.</p>}
    </div>
  )
}
