import { useMemo, useState } from 'react'
import { Database, Lock, Shuffle, Wand2 } from 'lucide-react'
import { Badge, Button, Card } from '../ui'
import { api, zc, type Summary } from './api'
import { usePilot } from './store'
import { SensorMap } from './SensorMap'
import { Sparkline } from './charts'

export function ZonesStep() {
  const p = usePilot()
  const s = p.sum!
  const bench = s.kind === 'benchmark'
  const zones = s.zones!, sens = s.sensor_table!, names = zones.map((z) => z.name)
  const [hl, setHl] = useState<number | null>(null)
  const [colorBy, setColorBy] = useState<'zone' | 'demand' | 'coverage'>('zone')
  const [k, setK] = useState(zones.length)
  const [assign, setAssign] = useState<Record<string, number>>({})
  const [rename, setRename] = useState<Record<number, string>>({})
  const prof = s.charts?.daily_profile
  const maxMean = Math.max(...sens.map((x) => x.mean), 1)
  const totalWin = zones.reduce((a, z) => a + z.train_windows, 0)

  const fill = useMemo(() => (i: number) => {
    const x = sens[i]
    if (colorBy === 'zone') return zc(x.zone)
    if (colorBy === 'coverage') return x.coverage > 0.99 ? '#34d399' : x.coverage > 0.95 ? '#a3e635' : x.coverage > 0.8 ? '#fbbf24' : '#f87171'
    const t = x.mean / maxMean
    return t < 0.35 ? '#38bdf8' : t < 0.6 ? '#818cf8' : t < 0.8 ? '#c084fc' : t < 0.92 ? '#f472b6' : '#fbbf24'
  }, [sens, colorBy, maxMean])

  const auto = () => p.run(async () => { p.setSum(await api<Summary>(`/cities/${p.city}/zones`, { method: 'PUT', json: { k } })); setAssign({}); setRename({}) }, 'Clustering sensors by demand pattern and location…')
  const apply = () => p.run(async () => {
    const nm = names.map((n, i) => (rename[i] ?? n).trim() || `Zone ${i + 1}`)
    const map: Record<string, string[]> = {}
    nm.forEach((n) => (map[n] = []))
    sens.forEach((x) => map[nm[assign[x.id] ?? x.zone]].push(x.id))
    p.setSum(await api<Summary>(`/cities/${p.city}/zones`, { method: 'PUT', json: { zone_map: map } })); setAssign({}); setRename({})
  }, 'Re-assigning sensors and checking each client has enough history…')
  const dirty = Object.keys(assign).length > 0 || Object.keys(rename).length > 0

  return (
    <div className="space-y-5">
      <div className="grid gap-5 xl:grid-cols-[1fr_400px]">
        <Card title="Sensor network & federated clients" subtitle={`${s.sensors} detectors in ${zones.length} zones. Each zone is one federated client: its readings stay on its own server. Zones came from: ${s.zone_how}.`}
          right={<div className="inline-flex rounded-xl bg-white/5 p-1 text-[12px] ring-1 ring-white/10">{(['zone', 'demand', 'coverage'] as const).map((c) => <button key={c} onClick={() => setColorBy(c)} className={`rounded-lg px-2.5 py-1 capitalize ${colorBy === c ? 'bg-sky-500 text-ink-950' : 'text-ink-300'}`}>{c}</button>)}</div>}>
          <SensorMap sensors={sens} geo={s.map} zoneNames={names} fill={fill} highlightZone={hl} height={780} />
          {colorBy !== 'zone' && (
            <div className="mt-2 flex gap-3 text-[11px] text-ink-400">
              {(colorBy === 'demand' ? [['#38bdf8', 'quiet'], ['#818cf8', ''], ['#c084fc', ''], ['#f472b6', ''], ['#fbbf24', 'busiest']] : [['#34d399', '> 99%'], ['#a3e635', '> 95%'], ['#fbbf24', '> 80%'], ['#f87171', 'lower']]).map(([c, l], i) => <span key={i} className="inline-flex items-center gap-1"><i className="h-2.5 w-2.5 rounded-full" style={{ background: c }} />{l}</span>)}
              <span>{colorBy === 'demand' ? 'mean flow in training period' : 'share of readings present'}</span>
            </div>
          )}
        </Card>
        <div className="space-y-3">
          {zones.map((z, i) => (
            <button key={z.zone} onMouseEnter={() => setHl(i)} onMouseLeave={() => setHl(null)} className={`card block w-full p-3.5 text-left transition hover:-translate-y-0.5 ${hl === i ? 'ring-1 ring-white/20' : ''}`} style={{ borderLeft: `3px solid ${zc(i)}` }}>
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2 text-[14px] font-semibold text-white"><span className="h-2.5 w-2.5 rounded-full" style={{ background: zc(i), boxShadow: `0 0 12px ${zc(i)}` }} />{z.name}</div>
                  <div className="mt-0.5 text-[11.5px] text-ink-400">Client {i + 1} · {z.n_sensors} sensors{z.sensors.length ? ` · ${z.sensors.slice(0, 3).join(', ')}${z.sensors.length > 3 ? '…' : ''}` : ''}</div>
                </div>
                <Badge tone="good"><Lock size={11} /> private</Badge>
              </div>
              {prof && prof.zones[i] && <div className="mt-2"><Sparkline values={prof.zones[i]} color={zc(i)} height={38} /><div className="flex justify-between text-[10px] text-ink-400"><span>00:00</span><span>average day</span><span>24:00</span></div></div>}
              <div className="mt-2 grid grid-cols-3 gap-2 text-[11.5px]">
                <div><div className="text-ink-400">Training windows</div><div className="num text-white">{z.train_windows.toLocaleString()}</div></div>
                <div><div className="text-ink-400">Share of data</div><div className="num text-white">{((100 * z.train_windows) / Math.max(totalWin, 1)).toFixed(1)}%</div></div>
                <div><div className="text-ink-400">Raw data / day</div><div className="num text-white">{z.raw_kb_per_day} KB</div></div>
              </div>
            </button>
          ))}
          <div className="rounded-xl bg-emerald-400/[0.06] p-3 text-[12px] text-emerald-100 ring-1 ring-emerald-400/15"><Database size={13} className="mr-1 inline" />Raw readings never leave a zone. Only model updates of the same fixed size travel to the aggregator, whatever the amount of data.</div>
        </div>
      </div>

      {!bench && (
        <Card title="Zone editor" subtitle="Re-cluster automatically, or move individual sensors between zones and rename zones (for example, one per agency). Every zone needs at least 200 training windows."
          right={<div className="flex items-center gap-2"><span className="text-[12px] text-ink-400">zones</span><input type="number" min={2} max={Math.max(2, Math.floor((s.sensors ?? 4) / 2))} value={k} onChange={(e) => setK(Number(e.target.value))} className="w-16 rounded-lg border border-white/10 bg-ink-800 px-2 py-1 text-[13px]" />
            <Button variant="ghost" onClick={auto} disabled={!!p.busy}><Wand2 size={14} /> Auto-cluster</Button><Button onClick={apply} disabled={!dirty || !!p.busy}><Shuffle size={14} /> Apply changes</Button></div>}>
          <div className="mb-3 flex flex-wrap gap-2">
            {names.map((n, i) => <input key={i} value={rename[i] ?? n} onChange={(e) => setRename({ ...rename, [i]: e.target.value })} className="rounded-lg border bg-ink-800 px-2 py-1 text-[12.5px] text-white" style={{ borderColor: `${zc(i)}88` }} />)}
          </div>
          <div className="max-h-80 overflow-auto rounded-xl ring-1 ring-white/5">
            <table className="w-full text-[12.5px]">
              <thead className="sticky top-0 bg-ink-850 text-left text-[11px] uppercase tracking-wider text-ink-400"><tr><th className="px-3 py-2">Sensor</th><th>Junction</th><th>Approach</th><th className="text-right">Mean</th><th className="text-right">Coverage</th><th className="px-3">Zone</th></tr></thead>
              <tbody>
                {sens.map((x) => (
                  <tr key={x.id} className="border-t border-white/5 hover:bg-white/[0.02]">
                    <td className="px-3 py-1.5 text-white">{x.id}</td><td className="text-ink-300">{x.junction ?? '–'}</td><td className="text-ink-300">{x.approach ?? '–'}</td>
                    <td className="num text-right">{x.mean}</td><td className="num text-right">{(x.coverage * 100).toFixed(1)}%</td>
                    <td className="px-3"><select value={assign[x.id] ?? x.zone} onChange={(e) => setAssign({ ...assign, [x.id]: Number(e.target.value) })} style={{ borderColor: zc(assign[x.id] ?? x.zone) }}>
                      {names.map((n, zi) => <option key={zi} value={zi}>{rename[zi] ?? n}</option>)}</select></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  )
}
