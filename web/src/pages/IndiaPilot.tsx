import { useCallback, useEffect, useState } from 'react'
import { AlertTriangle, BarChart3, LayoutDashboard, Boxes, BrainCircuit, CheckCircle2, Cpu, Database, ExternalLink, FileDown, Loader2, MapPin, Network, RefreshCw, Server, TrafficCone, X } from 'lucide-react'
import clsx from 'clsx'
import { Badge, Button, Card } from '../ui'
import { API_BASE, api } from '../pilot/api'
import { PilotProvider, usePilot } from '../pilot/store'
import { DataStep } from '../pilot/DataStep'
import { ZonesStep } from '../pilot/ZonesStep'
import { TrainStep } from '../pilot/TrainStep'
import { CompareStep } from '../pilot/CompareStep'
import { TwinStep } from '../pilot/TwinStep'
import { SignalsStep } from '../pilot/SignalsStep'
import { ReportsStep } from '../pilot/ReportsStep'
import { CityDashboard } from '../pilot/CityDashboard'

/** India Pilot: city workspace driven by the Python federated engine through ml/api.py.
 *  The other tabs run a JavaScript simulator in the browser on PeMS08; this tab never falls back to it. */
type Health = { engine: string; version: string } | null

export default function IndiaPilot() {
  const [health, setHealth] = useState<Health>(null)
  const [state, setState] = useState<'checking' | 'up' | 'down'>('checking')
  const check = useCallback(async () => {
    setState('checking')
    try {
      const ctl = new AbortController(); const tm = setTimeout(() => ctl.abort(), 3000)
      const h = await api<Health>('/health', { signal: ctl.signal }); clearTimeout(tm)
      setHealth(h); setState('up')
    } catch { setHealth(null); setState('down') }
  }, [])
  useEffect(() => { check() }, [check])

  if (state !== 'up') return (
    <div className="grid gap-5 md:grid-cols-2">
      <Card title="India Pilot · Python federated engine" subtitle="City data goes here: upload a CSV, validate it, create federated clients, train, forecast, plan signals.">
        <ul className="space-y-2 text-[13px] text-ink-300">
          <li><b className="text-white">Other tabs:</b> a JavaScript re-implementation running in your browser on PeMS08.</li>
          <li><b className="text-white">This tab:</b> the real NumPy engine (<code>ml/fedflow</code>) through <code>ml/api.py</code>. It never falls back to the browser simulator.</li>
        </ul>
      </Card>
      <Card title="Backend status" right={<Badge tone={state === 'down' ? 'bad' : 'default'}>{state === 'down' ? 'not reachable' : 'checking'}</Badge>}>
        {state === 'checking' ? <div className="flex items-center gap-2 text-ink-400"><Loader2 className="animate-spin" size={16} /> Contacting {API_BASE || 'the API'}…</div> : (
          <div className="space-y-3 text-[13px] text-ink-300">
            <p>The Python API is not running. Start it in a second terminal:</p>
            <pre className="rounded-lg bg-black/40 p-3 text-[12px] text-sky-200">cd ml{'\n'}python api.py</pre>
            <p className="text-ink-400">With <code>npm run dev</code> the Vite server forwards <code>/api</code> to http://127.0.0.1:8001. Or open http://127.0.0.1:8001 directly after <code>npm run build</code>.</p>
            <Button variant="ghost" onClick={check}><RefreshCw size={14} /> Retry</Button>
          </div>
        )}
      </Card>
    </div>
  )
  return <PilotProvider><Workspace health={health} /></PilotProvider>
}

const STEPS = [
  { id: 'overview', label: 'City dashboard', icon: LayoutDashboard },
  { id: 'data', label: 'Data & validation', icon: Database },
  { id: 'zones', label: 'Zones & clients', icon: MapPin },
  { id: 'train', label: 'Federated training', icon: BrainCircuit },
  { id: 'compare', label: 'Model comparison', icon: BarChart3 },
  { id: 'twin', label: 'Digital twin', icon: Network },
  { id: 'signals', label: 'Signal engine', icon: TrafficCone },
  { id: 'reports', label: 'Reports', icon: FileDown },
] as const
type Step = (typeof STEPS)[number]['id']

function Workspace({ health }: { health: Health }) {
  const p = usePilot()
  const [step, setStep] = useState<Step>(() => { try { return (sessionStorage.getItem('fedflow.pilot.step') as Step) || 'overview' } catch { return 'data' } })
  useEffect(() => { try { sessionStorage.setItem('fedflow.pilot.step', step) } catch { /* ignore */ } }, [step])
  const s = p.sum
  const has = !!s?.has_data, trained = !!s?.trained?.length
  const training = p.job?.status === 'running' || p.job?.status === 'queued'
  const done: Record<Step, boolean> = { overview: !!p.results, data: has, zones: has, train: trained, compare: !!p.results, twin: trained, signals: trained, reports: !!p.results }
  const needs: Partial<Record<Step, boolean>> = { zones: !has, train: !has, compare: !trained, twin: !trained, signals: !trained }

  const prov = s?.provenance ?? 'none'
  const banner = { synthetic_demo: 'bg-amber-400/10 ring-amber-400/30 text-amber-100', synthetic_sample: 'bg-amber-400/10 ring-amber-400/30 text-amber-100', uploaded: 'bg-emerald-400/10 ring-emerald-400/25 text-emerald-100', benchmark: 'bg-sky-400/10 ring-sky-400/25 text-sky-100', none: 'bg-white/5 ring-white/10 text-ink-300' }[prov]

  const flow = [
    ['CSV upload', !!s?.has_raw || has], ['Validation', has], ['Preprocessing', has], ['Sensor mapping', has], ['Zone creation', has], ['Client datasets', has],
    ['Federated training', trained || training], ['Secure aggregation', trained], ['Forecasting', trained], ['Dashboards', !!p.results],
  ] as [string, boolean][]

  return (
    <div className="space-y-5">
      <div className="relative overflow-hidden rounded-3xl p-6 ring-1 ring-white/10" style={{ background: 'radial-gradient(800px 300px at 0% 0%, #0ea5e933, transparent 60%), radial-gradient(700px 300px at 100% 0%, #a78bfa33, transparent 60%), linear-gradient(180deg,#0e1530,#0a1023)' }}>
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="mb-1 flex items-center gap-2 text-[12px] font-semibold uppercase tracking-[.14em] text-sky-300"><Cpu size={14} /> India Pilot · Python federated engine</div>
            <h1 className="font-[family-name:var(--font-display)] text-[28px] font-semibold tracking-tight text-white">{s?.label ?? 'City workspace'}</h1>
            <p className="mt-1 max-w-3xl text-[13.5px] text-ink-300">Upload a city's traffic CSV and run it through the same engine as the PeMS08 benchmark: validation, zones, federated training with secure aggregation, forecasts, a digital twin and signal plans.</p>
          </div>
          <div className="flex flex-col items-end gap-2">
            <div className="inline-flex rounded-xl bg-black/30 p-1 ring-1 ring-white/10">
              {p.cities.map((c) => <button key={c.id} onClick={() => p.setCity(c.id)} disabled={training} className={clsx('rounded-lg px-3 py-1.5 text-[12.5px] font-medium transition', p.city === c.id ? 'bg-white text-ink-950' : 'text-ink-300 hover:text-white disabled:opacity-40')}>{c.label}</button>)}
            </div>
            <div className="flex items-center gap-2 text-[11.5px] text-ink-400"><span className="relative flex h-2 w-2"><span className="absolute h-2 w-2 animate-ping rounded-full bg-emerald-400 opacity-60" /><span className="h-2 w-2 rounded-full bg-emerald-400" /></span><Server size={12} /> {health?.engine} · API v{health?.version}
              <a href={`${API_BASE}/ui/`} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-sky-300 hover:underline"><ExternalLink size={11} /> stand-alone UI</a></div>
          </div>
        </div>
        <div className="mt-5 flex flex-wrap items-center gap-1.5">
          {flow.map(([l, ok], i) => (
            <div key={l} className="flex items-center gap-1.5">
              <span className={clsx('inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11.5px] font-medium ring-1 transition', ok ? 'bg-emerald-400/10 text-emerald-200 ring-emerald-400/25' : 'bg-white/[0.03] text-ink-400 ring-white/10')}>
                {ok ? <CheckCircle2 size={12} /> : <span className="h-1.5 w-1.5 rounded-full bg-ink-400" />}{l}
              </span>
              {i < flow.length - 1 && <span className={clsx('h-px w-3', ok ? 'bg-emerald-400/50' : 'bg-white/10')} />}
            </div>
          ))}
        </div>
      </div>

      <div className={clsx('flex items-center gap-2 rounded-xl px-4 py-2.5 text-[13px] font-semibold ring-1', banner)}>
        {prov.startsWith('synthetic') ? <AlertTriangle size={16} /> : <Boxes size={16} />}
        <span>{s && s.has_raw && !s.has_data ? 'File loaded, not built yet. Press “Run the full pipeline” on the City dashboard, or open Data & validation.' : s?.data_label ?? 'Loading…'}</span>{s?.source && <span className="font-normal opacity-75">· {s.source}</span>}
        {s?.has_data && <span className="ml-auto font-normal opacity-80">{s.sensors} sensors · {s.zones?.length} zones · {s.interval_min}-min · {s.report?.days} days</span>}
      </div>

      {s?.trained?.includes('fedavg') && (
        <div className="glass flex flex-wrap items-center gap-2 px-4 py-2.5 text-[12.5px]">
          <span className="font-semibold text-white">Model trained on this dataset.</span><span className="text-ink-400">Run the decision-intelligence views on it (Python engine):</span>
          {[['sim', 'What-if simulator'], ['xai', 'Explainability'], ['signals/control', 'Adaptive signal control']].map(([r, l]) => (
            <button key={r} onClick={() => { location.hash = `${r}?src=api:${p.city}` }} className="rounded-lg bg-cyan-400/15 px-2.5 py-1 font-semibold text-cyan-100 ring-1 ring-cyan-300/35 hover:bg-cyan-400/25">{l} →</button>
          ))}
        </div>
      )}

      <nav className="sticky top-[50px] z-20 -mx-1 flex gap-1 overflow-x-auto rounded-2xl bg-ink-950/85 p-1.5 ring-1 ring-white/10 backdrop-blur-xl">
        {STEPS.map((st, i) => (
          <button key={st.id} onClick={() => setStep(st.id)} className={clsx('group flex shrink-0 items-center gap-2 rounded-xl px-3 py-2 text-[12.5px] font-medium transition',
            step === st.id ? 'bg-gradient-to-b from-sky-400/25 to-violet-400/15 text-white ring-1 ring-sky-400/40' : 'text-ink-400 hover:bg-white/5 hover:text-ink-200')}>
            <span className={clsx('grid h-5 w-5 place-items-center rounded-full text-[10.5px] font-bold', done[st.id] ? 'bg-emerald-400 text-ink-950' : step === st.id ? 'bg-sky-400 text-ink-950' : 'bg-white/10 text-ink-300')}>{done[st.id] ? '✓' : i + 1}</span>
            <st.icon size={14} />{st.label}
            {st.id === 'train' && training && <Loader2 size={13} className="animate-spin text-sky-300" />}
          </button>
        ))}
      </nav>

      {p.err && (
        <div role="alert" className="flex items-start gap-2 rounded-xl bg-red-500/10 px-4 py-2.5 text-[13px] text-red-200 ring-1 ring-red-400/25">
          <AlertTriangle size={16} className="mt-0.5 shrink-0" /><span className="flex-1">{p.err}</span><button onClick={() => p.setErr(null)}><X size={15} /></button>
        </div>
      )}

      {!s ? <div className="flex h-40 items-center justify-center gap-2 text-ink-400"><Loader2 className="animate-spin" /> Loading workspace…</div>
        : needs[step] ? (
          <Card title={needs[step] && !has ? 'Build a dataset first' : 'Train a model first'} subtitle={!has ? 'Load or upload data in step 1 and build the workspace.' : 'Run federated training in step 3. This view uses the trained global model.'}>
            <Button onClick={() => setStep(!has ? 'data' : 'train')}>{!has ? 'Go to Data & validation' : 'Go to Federated training'}</Button>
          </Card>
        ) : (
          <div key={`${p.city}-${step}`} className="rise">
            {step === 'overview' && <CityDashboard goStep={(x) => setStep(x)} />}
            {step === 'data' && <DataStep />}
            {step === 'zones' && <ZonesStep />}
            {step === 'train' && <TrainStep />}
            {step === 'compare' && <CompareStep />}
            {step === 'twin' && <TwinStep />}
            {step === 'signals' && <SignalsStep />}
            {step === 'reports' && <ReportsStep />}
          </div>
        )}
    </div>
  )
}
