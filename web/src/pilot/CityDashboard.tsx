// India Pilot · City dashboard: one-click run of the whole pipeline, city KPIs and the key graphs on one screen.
// Everything here reads the Python API (summary, quality, results, live job events); nothing is computed in the browser.
import { useEffect, useMemo, useState } from 'react'
import { ArrowRight, BrainCircuit, CheckCircle2, Database, FileSpreadsheet, Gauge, Loader2, Lock, MapPin, Play, ShieldCheck, Sparkles, Square, Timer, TrafficCone, Wand2 } from 'lucide-react'
import { api, type Sample } from './api'
import { usePilot } from './store'
import { Bars, LineArea, Spark } from '../components/charts'
import { ZONE_COLORS, fmtBytes } from '../ui'

const DOW = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
const METHOD_COLOR: Record<string, string> = { fedavg: '#22d3ee', fedprox: '#a78bfa', local: '#64748b', central: '#fb923c' }

export function CityDashboard({ goStep }: { goStep: (s: 'data' | 'zones' | 'train' | 'compare' | 'twin' | 'signals' | 'reports') => void }) {
  const p = usePilot()
  const s = p.sum
  const q = p.quality
  const r = p.results
  const has = !!s?.has_data
  const training = p.job?.status === 'running' || p.job?.status === 'queued'
  const [samples, setSamples] = useState<Sample[]>([])
  const [choice, setChoice] = useState<string>('current')
  const [rounds, setRounds] = useState(15)
  const [pace, setPace] = useState(true)
  useEffect(() => { api<Sample[]>('/samples').then(setSamples).catch(() => setSamples([])) }, [])
  useEffect(() => { if (!s?.has_raw && !has && choice === 'current') setChoice(samples[0]?.name ?? 'fedflow_sample_mumbai_4weeks_5min.csv') }, [s, has, samples, choice])

  const runAll = async () => { await p.run(() => p.quickstart({ ...(choice === 'current' ? {} : { sample: choice }), rounds, local_steps: 25, pace_ms: pace ? 350 : 0 }), 'quickstart'); setChoice('current') }

  // ---------------------------------------------------------------- live job progress
  const ev = p.job?.events ?? []
  const start = ev.find((e) => e.type === 'start')
  const phases = ev.filter((e) => e.type === 'phase')
  const phase = phases[phases.length - 1]
  const roundsEv = ev.filter((e) => e.type === 'round_end' && e.method === (phase?.method ?? 'fedavg'))
  const lastRound = roundsEv[roundsEv.length - 1]
  const totalRounds = Number(start?.rounds ?? p.job?.config?.rounds ?? rounds)
  const methodsAll = (start?.methods as string[] | undefined) ?? []
  const methodsDone = ev.filter((e) => e.type === 'method_done').length
  const valCurve = ev.filter((e) => e.type === 'round_end' && e.method === 'fedavg' && e.val_mae != null).map((e) => e.val_mae as number)
  const pct = methodsAll.length ? Math.min(100, ((methodsDone + (phase && (phase.method === 'fedavg' || phase.method === 'fedprox') ? (lastRound?.round ?? 0) / Math.max(totalRounds, 1) : 0)) / methodsAll.length) * 100) : 4

  // ---------------------------------------------------------------- dataset graphs
  const prof = s?.charts?.daily_profile
  const profile = useMemo(() => {
    if (!prof) return null
    const spd = prof.zones[0]?.length ?? 0
    const every = Math.max(1, Math.round(60 / prof.step_min) / 2)
    const idx = Array.from({ length: spd }, (_, i) => i).filter((i) => i % every === 0)
    const labels = idx.map((i) => { const m = i * prof.step_min; return `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}` })
    return { labels, series: prof.zones.map((z, k) => ({ name: prof.names[k], color: ZONE_COLORS[k % 8], values: idx.map((i) => z[i]) })) }
  }, [prof])
  const daily = s?.charts?.daily ?? []
  const split = { train: daily.filter((d) => d.split === 'train').length, val: daily.filter((d) => d.split === 'val').length }
  const junctions = new Set((s?.sensor_table ?? []).map((x) => x.junction).filter(Boolean)).size

  // ---------------------------------------------------------------- results
  const league = useMemo(() => {
    if (!r) return []
    const rows = Object.entries(r.methods).map(([k, m]) => ({ key: k, label: m.label, mae: m.avg.mae, color: METHOD_COLOR[k] ?? '#94a3b8', note: m.federated ? 'federated · raw data private' : k === 'central' ? 'pools all raw data' : 'each corridor alone' }))
    rows.push({ key: 'ha', label: 'Historical average', mae: r.baselines.historical_average.avg.mae, color: '#334155', note: 'baseline, no learning' })
    rows.push({ key: 'lv', label: 'Last value', mae: r.baselines.last_value.avg.mae, color: '#334155', note: 'baseline, no learning' })
    return rows.sort((a, b) => a.mae - b.mae)
  }, [r])
  const fed = r?.methods.fedavg, cen = r?.methods.central, loc = r?.methods.local
  const ha = r?.baselines.historical_average.avg.mae
  const zonesCmp = r && fed?.per_zone && loc?.per_zone ? Object.keys(fed.per_zone) : []
  const unit = `veh / ${s?.interval_min ?? 5} min`

  return (
    <div className="space-y-4">
      {/* ------------------------------------------------------------ one-click run */}
      <section className="card neon-edge overflow-hidden p-0">
        <div className="grid gap-0 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
          <div className="p-5">
            <div className="hud-title mb-2 flex items-center gap-2"><Sparkles size={13} /> Mumbai pilot · guided run</div>
            <h2 className="font-[family-name:var(--font-display)] text-[22px] font-semibold text-white">From a city CSV to federated forecasts and signal plans</h2>
            <p className="mt-1 text-[13px] text-ink-300">Four stages, all on the Python federated engine. Use the one-click run for the demo, or open each tab to go step by step.</p>
            <ol className="mt-4 grid gap-2 sm:grid-cols-2">
              {[
                { icon: FileSpreadsheet, t: 'Load city data', d: s?.source ? s.source : 'upload a CSV or pick a sample', ok: !!s?.has_raw || has, go: 'data' as const },
                { icon: ShieldCheck, t: 'Validate & build', d: q ? `quality ${q.score.value}/100 · ${s?.sensors} detectors` : 'clean, grid, split, map sensors', ok: has, go: 'data' as const },
                { icon: BrainCircuit, t: 'Federated training', d: training ? `running · ${phase?.label ?? 'starting'}` : r ? `FedAvg MAE ${fed?.avg.mae.toFixed(2)}` : 'corridors train, masked updates', ok: !!r, go: 'train' as const },
                { icon: TrafficCone, t: 'Forecast & act', d: r ? 'twin, signals, what-if, explanations' : 'needs a trained model', ok: !!r, go: 'twin' as const },
              ].map((x, i) => (
                <li key={x.t}>
                  <button onClick={() => goStep(x.go)} className={`flex w-full items-start gap-3 rounded-xl p-3 text-left ring-1 transition hover:bg-white/[0.06] ${x.ok ? 'bg-emerald-400/[0.06] ring-emerald-300/25' : 'bg-white/[0.03] ring-white/10'}`}>
                    <span className={`mt-0.5 grid h-8 w-8 shrink-0 place-items-center rounded-full ${x.ok ? 'bg-emerald-400 text-ink-950' : 'bg-white/10 text-ink-200'}`}>{x.ok ? <CheckCircle2 size={16} /> : <x.icon size={15} />}</span>
                    <span className="min-w-0"><span className="block text-[13px] font-semibold text-white">{i + 1} · {x.t}</span><span className="block truncate text-[11.5px] text-ink-400">{x.d}</span></span>
                  </button>
                </li>
              ))}
            </ol>
          </div>
          <div className="border-t border-white/5 bg-gradient-to-br from-cyan-400/[0.07] to-violet-400/[0.06] p-5 lg:border-l lg:border-t-0">
            {training ? (
              <div>
                <div className="flex items-center justify-between"><span className="flex items-center gap-2 text-[13px] font-semibold text-white"><Loader2 size={15} className="animate-spin text-cyan-300" /> {phase?.label ?? 'Starting'}</span><span className="num text-[12px] text-ink-300">{p.job?.elapsed_s?.toFixed(0) ?? 0} s</span></div>
                <div className="mt-3 h-2.5 overflow-hidden rounded-full bg-white/10"><div className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-violet-400 transition-all duration-500" style={{ width: `${pct}%` }} /></div>
                <div className="mt-2 flex justify-between text-[11.5px] text-ink-400"><span>{lastRound ? `round ${lastRound.round} / ${totalRounds}` : 'broadcasting the global model'}</span><span>{methodsDone} / {methodsAll.length || '…'} methods done</span></div>
                <div className="mt-3 rounded-xl bg-black/20 p-3 ring-1 ring-white/5">
                  <div className="label mb-1">Validation error per round (FedAvg)</div>
                  {valCurve.length > 1 ? <Spark values={valCurve} height={52} /> : <div className="h-[52px] text-[11.5px] text-ink-400">waiting for the first round…</div>}
                  <div className="mt-1 text-[11.5px] text-ink-300">latest <b className="num text-cyan-200">{valCurve.length ? valCurve[valCurve.length - 1].toFixed(2) : '–'}</b> {unit}</div>
                </div>
                <div className="mt-3 flex items-center justify-between text-[11.5px] text-ink-400"><span className="flex items-center gap-1.5"><Lock size={12} /> only masked model updates leave each corridor</span><button onClick={() => p.cancel()} className="inline-flex items-center gap-1 rounded-lg bg-rose-500/15 px-2.5 py-1 text-rose-200 ring-1 ring-rose-400/30"><Square size={11} /> Stop</button></div>
              </div>
            ) : (
              <div>
                <div className="label mb-2">Dataset for the run</div>
                <div className="space-y-1.5">
                  {(s?.has_raw || has) && (
                    <label className={`flex cursor-pointer items-center gap-2 rounded-lg px-3 py-2 text-[12.5px] ring-1 ${choice === 'current' ? 'bg-cyan-400/10 ring-cyan-300/40 text-white' : 'bg-white/[0.03] ring-white/10 text-ink-300'}`}>
                      <input type="radio" checked={choice === 'current'} onChange={() => setChoice('current')} /> Current file: <b className="truncate">{s?.source || 'loaded data'}</b>
                    </label>
                  )}
                  {samples.map((x) => (
                    <label key={x.name} className={`flex cursor-pointer items-center gap-2 rounded-lg px-3 py-2 text-[12.5px] ring-1 ${choice === x.name ? 'bg-cyan-400/10 ring-cyan-300/40 text-white' : 'bg-white/[0.03] ring-white/10 text-ink-300'}`}>
                      <input type="radio" checked={choice === x.name} onChange={() => setChoice(x.name)} /> <span className="truncate">{x.name.replace('fedflow_sample_', '').replace('.csv', '').replace(/_/g, ' ')}</span><span className="ml-auto shrink-0 rounded bg-amber-400/15 px-1.5 text-[10px] font-semibold text-amber-200">synthetic</span>
                    </label>
                  ))}
                </div>
                <div className="mt-3 grid grid-cols-2 gap-3 text-[12px] text-ink-300">
                  <label>Rounds <span className="num float-right text-white">{rounds}</span><input type="range" min={5} max={30} value={rounds} onChange={(e) => setRounds(Number(e.target.value))} /></label>
                  <label className="flex items-center gap-2 self-end"><input type="checkbox" checked={pace} onChange={(e) => setPace(e.target.checked)} /> Demo pacing (easier to follow)</label>
                </div>
                <button onClick={runAll} disabled={p.busy === 'quickstart'} className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-400 to-sky-500 px-4 py-3 text-[14px] font-bold text-ink-950 shadow-[0_10px_30px_-10px_#22d3ee] transition hover:brightness-110 disabled:opacity-50">
                  {p.busy === 'quickstart' ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />} Run the full pipeline
                </button>
                <p className="mt-2 text-[11px] leading-snug text-ink-400">Validates and builds with the detected column mapping, then trains FedAvg, FedProx, local-only and centralised models. To change the mapping, use the Data &amp; validation tab.</p>
              </div>
            )}
          </div>
        </div>
      </section>

      {has && s && (
        <>
          {/* ------------------------------------------------------------ KPIs */}
          <div className="grid gap-3 sm:grid-cols-3 xl:grid-cols-6">
            {[
              ['Detectors', s.sensors ?? 0, `${junctions || '–'} junctions`, '#22d3ee', MapPin],
              ['Corridors = clients', s.zones?.length ?? 0, 'each trains on its own data', '#a78bfa', BrainCircuit],
              ['History', `${s.report?.days?.toFixed(0) ?? '–'} d`, `${split.train} train · ${split.val} val · rest test`, '#34d399', Database],
              ['Interval', `${s.interval_min} min`, `${s.report?.rows_used?.toLocaleString('en-IN') ?? '–'} readings`, '#fbbf24', Timer],
              ['Data quality', q ? `${q.score.value}` : '–', q ? `${s.report?.missing_after_cleaning_pct ?? 0}% missing after cleaning` : '', q && q.score.value >= 80 ? '#34d399' : '#fbbf24', Gauge],
              ['Raw data shared', '0 bytes', 'only model updates move', '#34d399', Lock],
            ].map(([k, v, sub, c, Icon]) => {
              const I = Icon as typeof Lock
              return (
                <div key={k as string} className="card neon-edge p-3.5">
                  <div className="flex items-center justify-between"><span className="label">{k as string}</span><I size={14} style={{ color: c as string }} /></div>
                  <div className="num kpi-glow mt-1.5 text-[24px] font-semibold leading-none" style={{ color: c as string }}>{v as string}</div>
                  <div className="mt-1 text-[11px] text-ink-400">{sub as string}</div>
                </div>
              )
            })}
          </div>

          {/* ------------------------------------------------------------ dataset graphs */}
          <div className="grid gap-4 xl:grid-cols-2">
            <section className="card neon-edge p-4">
              <div className="mb-1 text-[13.5px] font-semibold text-white">How the city moves: average day per corridor</div>
              <div className="mb-2 text-[11.5px] text-ink-400">Mean flow per detector ({unit}) at each time of day, from the uploaded file</div>
              {profile && <LineArea labels={profile.labels} height={200} xTicks={8} series={profile.series} />}
            </section>
            <section className="card neon-edge p-4">
              <div className="mb-1 text-[13.5px] font-semibold text-white">Daily traffic volume and the chronological split</div>
              <div className="mb-2 text-[11.5px] text-ink-400">Vehicles counted per day, all detectors · shaded: train (cyan), validation (violet), held-out test (amber)</div>
              <LineArea labels={daily.map((d) => `${DOW[d.dow]} ${d.day + 1}`)} height={200} xTicks={7} unit=" veh" bands={[
                { from: 0, to: Math.max(split.train - 0.5, 0), color: '#22d3ee10' }, { from: Math.max(split.train - 0.5, 0), to: split.train + split.val - 0.5, color: '#a78bfa1c' }, { from: split.train + split.val - 0.5, to: daily.length - 1, color: '#fbbf2417' },
              ]} series={[{ name: 'Daily total', color: '#22d3ee', values: daily.map((d) => d.total), area: true }]} />
            </section>
          </div>
        </>
      )}

      {/* ------------------------------------------------------------ results */}
      {r && fed && (
        <>
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <Headline title="Federated vs pooled data" big={`${fed.avg.mae.toFixed(2)} vs ${cen ? cen.avg.mae.toFixed(2) : '–'}`} sub={`FedAvg vs centralised MAE (${unit}), held-out days`} color="#22d3ee" />
            <Headline title="Better than the baseline" big={ha ? `${(((ha - fed.avg.mae) / ha) * 100).toFixed(1)}%` : '–'} sub={`lower error than the historical average (${ha?.toFixed(2)})`} color="#34d399" />
            <Headline title="Data that crossed the network" big={fmtBytes(fed.bytes_up)} sub={fed.bytes_up > r.meta.raw_bytes_centralised ? `vs ${fmtBytes(r.meta.raw_bytes_centralised)} raw: on a small file updates cost more; the gain is that raw data stays home` : `masked updates vs ${fmtBytes(r.meta.raw_bytes_centralised)} of raw readings`} color="#a78bfa" />
            <Headline title="Training time" big={`${Object.values(r.methods).reduce((a, m) => a + (m.duration_s || 0), 0).toFixed(0)} s`} sub={`${r.meta.zones} corridors · ${fed.rounds} rounds · ${r.meta.params.toLocaleString('en-IN')} parameters`} color="#fbbf24" />
          </div>
          <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
            <section className="card neon-edge p-4">
              <div className="mb-1 text-[13.5px] font-semibold text-white">Accuracy league</div>
              <div className="mb-3 text-[11.5px] text-ink-400">Average error over all horizons on the held-out test days ({unit}, lower is better)</div>
              <div className="space-y-2">
                {league.map((x) => {
                  const max = Math.max(...league.map((y) => y.mae)) * 1.05
                  return (
                    <div key={x.key} className="grid grid-cols-[150px_1fr_56px] items-center gap-2 text-[12px]">
                      <span className="truncate text-ink-200" title={x.note}>{x.label}</span>
                      <div className="h-5 rounded bg-white/[0.04]"><div className="flex h-full items-center rounded pl-2 text-[10px] font-semibold text-ink-950 transition-all duration-700" style={{ width: `${(x.mae / max) * 100}%`, background: x.color, boxShadow: x.key === 'fedavg' ? '0 0 14px #22d3ee66' : undefined }}>{x.key === 'fedavg' ? 'raw data private' : ''}</div></div>
                      <span className="num text-right text-white">{x.mae.toFixed(2)}</span>
                    </div>
                  )
                })}
              </div>
            </section>
            <section className="card neon-edge p-4">
              <div className="mb-1 text-[13.5px] font-semibold text-white">Each corridor: training alone vs in the federation</div>
              <div className="mb-2 text-[11.5px] text-ink-400">Test MAE per corridor ({unit}). Federation helps most where a corridor has little or unusual data.</div>
              {zonesCmp.length ? (
                <Bars groups={zonesCmp.map((z) => (z.length > 14 ? `${z.slice(0, 13)}…` : z))} height={190} series={[
                  { name: 'Corridor alone', color: '#64748b', values: zonesCmp.map((z) => loc!.per_zone![z].mae) },
                  { name: 'Federated (FedAvg)', color: '#22d3ee', values: zonesCmp.map((z) => fed.per_zone![z].mae) },
                ]} />
              ) : <p className="text-[12.5px] text-ink-400">Train with the local-only method enabled to see this comparison.</p>}
            </section>
          </div>
          {fed.history && fed.history.length > 1 && (
            <section className="card neon-edge p-4">
              <div className="mb-1 text-[13.5px] font-semibold text-white">Learning curve of the shared model</div>
              <div className="mb-2 text-[11.5px] text-ink-400">Validation error after each communication round · every round costs {fmtBytes(r.meta.bytes_per_update)} per corridor</div>
              <LineArea labels={fed.history.map((h) => `R${h.round}`)} height={150} xTicks={10} series={[{ name: 'FedAvg validation MAE', color: '#22d3ee', values: fed.history.map((h) => h.val_mae), area: true }, ...(r.methods.fedprox?.history ? [{ name: 'FedProx', color: '#a78bfa', values: r.methods.fedprox.history.map((h) => h.val_mae), dashed: true }] : [])]} />
            </section>
          )}
          <div className="glass flex flex-wrap items-center gap-2 px-4 py-3 text-[12.5px]">
            <span className="mr-1 font-semibold text-white">Use the trained model:</span>
            <NextBtn icon={MapPin} label="Digital twin" onClick={() => goStep('twin')} />
            <NextBtn icon={TrafficCone} label="Signal engine" onClick={() => goStep('signals')} />
            <NextBtn icon={Wand2} label="What-if simulator" onClick={() => { location.hash = `sim?src=api:${p.city}` }} />
            <NextBtn icon={Sparkles} label="Explainability" onClick={() => { location.hash = `xai?src=api:${p.city}` }} />
            <NextBtn icon={TrafficCone} label="Adaptive signal control" onClick={() => { location.hash = `signals/control?src=api:${p.city}` }} />
          </div>
        </>
      )}
      {!has && !training && <p className="text-[12px] text-ink-400">Tip: pick “mumbai 4weeks 5min” and press Run for a complete demo in under a minute. Your own file: upload it in the Data &amp; validation tab first.</p>}
    </div>
  )
}

function Headline({ title, big, sub, color }: { title: string; big: string; sub: string; color: string }) {
  return (
    <div className="card neon-edge p-4">
      <div className="label">{title}</div>
      <div className="num kpi-glow mt-1.5 text-[26px] font-semibold leading-none" style={{ color }}>{big}</div>
      <div className="mt-1.5 text-[11.5px] text-ink-400">{sub}</div>
    </div>
  )
}

function NextBtn({ icon: Icon, label, onClick }: { icon: typeof Lock; label: string; onClick: () => void }) {
  return <button onClick={onClick} className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-400/15 px-3 py-1.5 font-semibold text-cyan-100 ring-1 ring-cyan-300/35 hover:bg-cyan-400/25"><Icon size={14} />{label}<ArrowRight size={12} /></button>
}
