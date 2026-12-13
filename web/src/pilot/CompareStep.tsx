import { Award, Gauge as GaugeIcon, Network, ShieldCheck, TrendingDown } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, ReferenceLine, LabelList } from 'recharts'
import { Badge, Card, Stat } from '../ui'
import { bytes, fmt, url, type Metric } from './api'
import { usePilot } from './store'
import { tooltipStyle } from './charts'

const COL: Record<string, string> = { fedavg: '#38bdf8', fedprox: '#a78bfa', local: '#94a3b8', central: '#f87171', historical_average: '#fbbf24', last_value: '#64748b' }

export function CompareStep() {
  const { results: r, sum } = usePilot()
  if (!r) return <Card title="No completed training run yet" subtitle="Train in step 3. Every number on this page is computed by running the trained models on the held-out test period." />
  const m = r.methods, meta = r.meta, hl = meta.horizon_labels
  const order = ['fedavg', 'fedprox', 'local', 'central'].filter((k) => m[k])
  const fa = m.fedavg, lo = m.local, ce = m.central, ha = r.baselines.historical_average
  const pct = (a: number, b: number) => (100 * (a - b)) / b
  const unit = `veh / ${meta.interval_min} min`

  const bars = [...order.map((k) => ({ k, name: m[k].label.replace(' benchmark', ''), mae: m[k].avg.mae, rmse: m[k].avg.rmse })),
    { k: 'historical_average', name: 'Historical avg', mae: ha.avg.mae, rmse: ha.avg.rmse }, { k: 'last_value', name: 'Last value', mae: r.baselines.last_value.avg.mae, rmse: r.baselines.last_value.avg.rmse }]
    .sort((a, b) => a.mae - b.mae)
  const horizon = hl.map((h) => {
    const row: Record<string, number | string> = { h: `+${h.replace('min', ' min')}` }
    order.forEach((k) => (row[k] = (m[k][h] as Metric).mae))
    row.historical_average = (ha[h] as Metric).mae
    return row
  })
  const zn = meta.zone_names
  const perZone = zn.map((z) => {
    const row: Record<string, number | string | null> = { zone: z.length > 16 ? z.slice(0, 15) + '…' : z }
    order.forEach((k) => (row[k] = m[k].per_zone?.[z]?.mae ?? null))
    const f = m.fedavg.per_zone?.[z]?.mae, l = m.local?.per_zone?.[z]?.mae
    row.gain = f != null && l != null ? -pct(f, l) : null
    return row
  })
  const conv = (fa.history ?? []).map((h, i) => ({ round: h.round, fedavg: h.val_mae, fedprox: m.fedprox?.history?.[i]?.val_mae ?? null }))
  const sens = Object.entries(fa.per_sensor ?? {}).filter((x): x is [string, number] => x[1] != null).sort((a, b) => b[1] - a[1])
  const hard = sens.slice(0, 10).map(([id, v]) => ({ id, v }))
  const comm = order.map((k) => ({ k, name: m[k].label.replace(' benchmark', ''), mb: m[k].bytes_total / 1e6 }))
  const winner = bars[0]

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-2 rounded-xl bg-sky-400/[0.06] px-4 py-2.5 text-[12.5px] text-sky-100 ring-1 ring-sky-400/15">
        <GaugeIcon size={15} /> Every number below comes from executing the models on the held-out test period ({meta.test_steps.toLocaleString()} steps, {meta.test_windows.toLocaleString()} windows) of run {r.finished_at}{r.restored_from_disk ? ' (restored from disk)' : ''}. Nothing is typed in.
        <a className="ml-auto text-sky-300 hover:underline" href={url(`/cities/${sum?.city}/report/comparison.csv`)}>comparison.csv</a>
      </div>
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
        <Stat label="FedAvg MAE" value={fmt(fa.avg.mae)} unit={unit} tone="brand" hint={`RMSE ${fmt(fa.avg.rmse)} · MAPE ${fmt(fa.avg.mape, 1)}%`} icon={<Network size={16} />} />
        <Stat label="vs local-only" value={lo ? `${pct(fa.avg.mae, lo.avg.mae) > 0 ? '+' : ''}${fmt(pct(fa.avg.mae, lo.avg.mae), 1)}%` : '–'} tone={lo && fa.avg.mae < lo.avg.mae ? 'good' : 'warn'} hint="error change from collaborating" icon={<TrendingDown size={16} />} />
        <Stat label="vs centralised" value={ce ? `${pct(fa.avg.mae, ce.avg.mae) > 0 ? '+' : ''}${fmt(pct(fa.avg.mae, ce.avg.mae), 1)}%` : '–'} tone={ce && fa.avg.mae <= ce.avg.mae * 1.05 ? 'good' : 'warn'} hint="price of not pooling raw data" icon={<ShieldCheck size={16} />} />
        <Stat label="vs historical avg" value={`${pct(fa.avg.mae, ha.avg.mae) > 0 ? '+' : ''}${fmt(pct(fa.avg.mae, ha.avg.mae), 1)}%`} tone={fa.avg.mae < ha.avg.mae ? 'good' : 'bad'} hint="the simple baseline to beat" />
        <Stat label="Best method" value={winner.name} tone="good" hint={`MAE ${fmt(winner.mae)}`} icon={<Award size={16} />} />
      </div>

      <div className="grid gap-5 xl:grid-cols-2">
        <Card title="Accuracy league table" subtitle={`Mean absolute error over all horizons (${unit}); lower is better. Baselines need no training.`}>
          <div className="h-72">
            <ResponsiveContainer>
              <BarChart data={bars} layout="vertical" margin={{ left: 20, right: 54 }}>
                <CartesianGrid horizontal={false} /><XAxis type="number" tickLine={false} axisLine={false} domain={[0, 'auto']} />
                <YAxis type="category" dataKey="name" tickLine={false} axisLine={false} width={104} />
                <Tooltip contentStyle={tooltipStyle} formatter={(v) => fmt(Number(v), 3)} />
                <Bar isAnimationActive={false} dataKey="mae" name="MAE" radius={[0, 6, 6, 0]} barSize={22}>
                  {bars.map((b) => <Cell key={b.k} fill={COL[b.k]} fillOpacity={b.k === 'historical_average' || b.k === 'last_value' ? 0.55 : 0.95} />)}
                  <LabelList dataKey="mae" position="right" formatter={(v: unknown) => fmt(Number(v))} fill="#fff" fontSize={11.5} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="Error grows with the horizon" subtitle="MAE at each forecast horizon. Federated models should track centralised, and stay under the historical average.">
          <div className="h-72">
            <ResponsiveContainer>
              <LineChart data={horizon} margin={{ left: -8, right: 12, top: 8 }}>
                <CartesianGrid vertical={false} /><XAxis dataKey="h" tickLine={false} axisLine={false} /><YAxis tickLine={false} axisLine={false} width={44} domain={['auto', 'auto']} />
                <Tooltip contentStyle={tooltipStyle} formatter={(v) => fmt(Number(v), 3)} /><Legend />
                {order.map((k) => <Line key={k} isAnimationActive={false} dataKey={k} name={m[k].label.replace(' benchmark', '')} stroke={COL[k]} strokeWidth={k === 'fedavg' ? 3 : 2} dot={{ r: 3.5 }} strokeDasharray={k === 'local' ? '5 4' : undefined} />)}
                <Line isAnimationActive={false} dataKey="historical_average" name="Historical avg" stroke={COL.historical_average} strokeDasharray="2 4" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <div className="grid gap-5 xl:grid-cols-[1.4fr_1fr]">
        <Card title="Per-zone accuracy" subtitle="Each zone's error with the shared federated model vs a model trained only on its own data. Badges show the federation gain. Axis zoomed (does not start at 0).">
          <div className="h-72">
            <ResponsiveContainer>
              <BarChart data={perZone} margin={{ left: -8, right: 8, top: 8 }} barGap={2}>
                <CartesianGrid vertical={false} /><XAxis dataKey="zone" tickLine={false} axisLine={false} interval={0} /><YAxis tickLine={false} axisLine={false} width={44} domain={[(d: number) => Math.max(0, Math.floor(d * 0.9)), (d: number) => Math.ceil(d * 1.02 * 10) / 10]} allowDataOverflow />
                <Tooltip contentStyle={tooltipStyle} formatter={(v) => fmt(Number(v), 3)} /><Legend />
                {order.map((k) => <Bar key={k} isAnimationActive={false} dataKey={k} name={m[k].label.replace(' benchmark', '')} fill={COL[k]} radius={[4, 4, 0, 0]} />)}
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-2 flex flex-wrap gap-1.5">{perZone.map((z) => z.gain != null && <Badge key={String(z.zone)} tone={Number(z.gain) > 0 ? 'good' : 'warn'}>{z.zone}: {Number(z.gain) > 0 ? '−' : '+'}{fmt(Math.abs(Number(z.gain)), 1)}% error vs alone</Badge>)}</div>
        </Card>
        <Card title="Convergence" subtitle="Validation MAE after each round.">
          <div className="h-72">
            <ResponsiveContainer>
              <LineChart data={conv} margin={{ left: -8, right: 12, top: 8 }}>
                <CartesianGrid vertical={false} /><XAxis dataKey="round" tickLine={false} axisLine={false} /><YAxis tickLine={false} axisLine={false} width={44} domain={['auto', 'auto']} />
                <Tooltip contentStyle={tooltipStyle} formatter={(v) => fmt(Number(v), 3)} /><Legend />
                <Line isAnimationActive={false} dataKey="fedavg" name="FedAvg" stroke={COL.fedavg} strokeWidth={2.4} dot={false} />
                {m.fedprox && <Line isAnimationActive={false} dataKey="fedprox" name="FedProx" stroke={COL.fedprox} strokeWidth={2} dot={false} strokeDasharray="5 3" />}
                <ReferenceLine y={ha.avg.mae} stroke={COL.historical_average} strokeDasharray="3 4" label={{ value: 'hist. avg (test)', fill: '#fbbf24', fontSize: 10, position: 'insideTopRight' }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <div className="grid gap-5 xl:grid-cols-3">
        <Card title="Communication cost" subtitle={`Federated: ${bytes(meta.bytes_per_update)} per update, up and down. Centralised: all raw training data sent once.`}>
          <div className="h-56">
            <ResponsiveContainer>
              <BarChart data={comm} margin={{ left: -8, right: 30, top: 14 }}>
                <CartesianGrid vertical={false} /><XAxis dataKey="name" tickLine={false} axisLine={false} /><YAxis tickLine={false} axisLine={false} width={58} tickFormatter={(v) => `${Number(v).toFixed(1)} MB`} />
                <Tooltip contentStyle={tooltipStyle} formatter={(v) => `${fmt(Number(v), 3)} MB`} />
                <Bar isAnimationActive={false} dataKey="mb" name="Data exchanged" radius={[6, 6, 0, 0]}>{comm.map((c) => <Cell key={c.k} fill={COL[c.k]} />)}<LabelList dataKey="mb" position="top" formatter={(v: unknown) => `${fmt(Number(v), 2)}`} fill="#cdd5f3" fontSize={11} /></Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="text-[11.5px] text-ink-400">For small aggregated counts raw data can be cheaper than many rounds. The reason to federate is ownership and privacy: the centralised bar is raw readings leaving every agency.</p>
        </Card>
        <Card title="Hardest detectors" subtitle="Highest FedAvg error on the test period: where to look first.">
          <div className="space-y-1.5">
            {hard.map((x) => (
              <div key={x.id} className="flex items-center gap-2 text-[12px]">
                <span className="w-32 shrink-0 truncate text-ink-300" title={x.id}>{x.id}</span>
                <div className="h-2.5 flex-1 rounded-full bg-white/5"><div className="h-full rounded-full bg-gradient-to-r from-amber-400 to-rose-500" style={{ width: `${(100 * x.v) / hard[0].v}%` }} /></div>
                <span className="num w-12 text-right text-white">{fmt(x.v)}</span>
              </div>
            ))}
          </div>
          {sens.length > 0 && <p className="mt-3 text-[11.5px] text-ink-400">Easiest: {sens.slice(-1)[0][0]} ({fmt(sens.slice(-1)[0][1])}). Error scales with traffic volume, so busy detectors appear here first.</p>}
        </Card>
        <Card title="Run settings & privacy" subtitle="Exactly what produced these numbers.">
          <dl className="grid grid-cols-2 gap-x-3 gap-y-2 text-[12px]">
            {[['Model', `${meta.model.toUpperCase()} · ${meta.params.toLocaleString()} params`], ['Zones (clients)', String(meta.zones)], ['Sensors', String(meta.sensors)], ['Rounds', String(meta.config.rounds)],
              ['Local steps', String(meta.config.local_steps)], ['Dropout', `${Math.round(Number(meta.config.dropout) * 100)}%`], ['Clip', meta.privacy.clip ? String(meta.privacy.clip) : 'off'], ['DP noise σ', meta.privacy.noise ? String(meta.privacy.noise) : 'off'],
              ['Secure aggregation', meta.privacy.secure_agg ? 'on' : 'off'], ['ε (δ = 1e-5)', meta.privacy.dp_epsilon != null ? String(meta.privacy.dp_epsilon) : '–'], ['Training windows', meta.train_windows.toLocaleString()], ['Test windows', meta.test_windows.toLocaleString()]].map(([k, v]) => (
              <div key={k}><dt className="text-ink-400">{k}</dt><dd className="num text-white">{v}</dd></div>
            ))}
          </dl>
          <p className="mt-3 text-[11px] leading-snug text-ink-400">{meta.privacy.note}</p>
        </Card>
      </div>

      <Card title="Full comparison table">
        <div className="overflow-x-auto">
          <table className="w-full text-[12.5px]">
            <thead className="text-left text-[11px] uppercase tracking-wider text-ink-400"><tr><th className="py-2">Method</th><th className="text-right">MAE</th><th className="text-right">RMSE</th><th className="text-right">MAPE %</th>{hl.map((h) => <th key={h} className="text-right">+{h}</th>)}<th className="text-right">Rounds</th><th className="text-right">Exchanged</th><th className="text-right">Train time</th></tr></thead>
            <tbody>
              {[...order.map((k) => ({ k, label: m[k].label, x: m[k] as unknown as Record<string, Metric>, avg: m[k].avg, rounds: m[k].rounds, b: m[k].bytes_total, d: m[k].duration_s, fed: m[k].federated })),
                { k: 'historical_average', label: 'Historical average (baseline)', x: ha as unknown as Record<string, Metric>, avg: ha.avg, rounds: 0, b: -1, d: -1, fed: false },
                { k: 'last_value', label: 'Last value (baseline)', x: r.baselines.last_value as unknown as Record<string, Metric>, avg: r.baselines.last_value.avg, rounds: 0, b: -1, d: -1, fed: false }].map((row) => (
                <tr key={row.k} className={`border-t border-white/5 ${row.avg.mae === winner.mae ? 'bg-emerald-400/[0.06]' : ''}`}>
                  <td className="py-2 text-white"><span className="mr-2 inline-block h-2 w-2 rounded-full" style={{ background: COL[row.k] }} />{row.label} {row.fed && <Badge tone="brand">federated</Badge>}</td>
                  <td className="num text-right text-white">{fmt(row.avg.mae)}</td><td className="num text-right">{fmt(row.avg.rmse)}</td><td className="num text-right">{fmt(row.avg.mape, 1)}</td>
                  {hl.map((h) => <td key={h} className="num text-right">{fmt(row.x[h]?.mae)}</td>)}
                  <td className="num text-right">{row.rounds || '–'}</td><td className="num text-right">{row.b < 0 ? '–' : bytes(row.b)}</td><td className="num text-right">{row.d < 0 ? '–' : `${fmt(row.d, 1)} s`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  )
}
