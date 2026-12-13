// Data-source picker shared by Simulations, Explainability and Signal Control, plus the time cursor for that source.
import { useEffect, useState, type ReactNode } from 'react'
import { CircleAlert, Database, Loader2, Server } from 'lucide-react'
import { LAGS, stepLabel } from '../engine/data'
import { apiDefaultT, apiState, apiTime, parseSource, sourceKey, type ApiSummary, type Source } from '../engine/sources'
import { useApp, go } from '../state'

export type SourceCtx = {
  src: Source
  ready: boolean
  summary: ApiSummary | null
  t: number; setT: (t: number) => void
  tMin: number; tMax: number
  timeLabel: (t: number) => string
  provenance: string
  error: string | null
}

const OPTIONS = [
  { key: 'pems', label: 'PeMS08 replay · browser engine' },
  { key: 'api:mumbai', label: 'India Pilot · Mumbai workspace (Python API)' },
  { key: 'api:usa', label: 'USA benchmark workspace (Python API)' },
]

export function useSource(initial?: string | null): [SourceCtx, (k: string) => void] {
  const { pems, t: appT, setT: setAppT, a } = useApp()
  const [key, setKey] = useState(() => initial || (() => { try { return localStorage.getItem('fedflow.source') || 'pems' } catch { return 'pems' } })())
  const [summary, setSummary] = useState<ApiSummary | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [apiT, setApiT] = useState(0)
  const src = parseSource(key)
  useEffect(() => {
    try { localStorage.setItem('fedflow.source', key) } catch { /* ignore */ }
    if (src.kind === 'pems') { setSummary(null); setError(null); return }
    let live = true
    setSummary(null); setError(null)
    apiState(src.city).then((s) => {
      if (!live) return
      if (s.ok) { setSummary(s.summary); setApiT(apiDefaultT(s.summary)) } else setError(s.message)
    })
    return () => { live = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  const ctx: SourceCtx = src.kind === 'pems'
    ? { src, ready: true, summary: null, t: appT, setT: setAppT, tMin: LAGS, tMax: pems.maxT, timeLabel: (t) => stepLabel(a.test.t0 + t), provenance: 'benchmark', error: null }
    : { src, ready: !!summary, summary, t: apiT, setT: setApiT, tMin: summary ? summary.t_val + 12 : 0, tMax: summary ? summary.steps : 0, timeLabel: (t) => (summary ? apiTime(summary, t) : ''), provenance: summary?.provenance ?? '', error }
  return [ctx, setKey]
}

export const provenanceLabel = (p: string) => ({
  benchmark: 'Real detector data · PeMS08 (California)', synthetic_demo: 'SYNTHETIC demonstration data, not real Mumbai readings', synthetic_sample: 'SYNTHETIC sample file, not real Mumbai readings', uploaded: 'Uploaded dataset (provided by you; not verified by FedFlow)',
} as Record<string, string>)[p] ?? p

export function SourceBar({ ctx, onChange, children }: { ctx: SourceCtx; onChange: (k: string) => void; children?: ReactNode }) {
  const synthetic = ctx.provenance.startsWith('synthetic')
  return (
    <div className="glass flex flex-wrap items-center gap-3 px-3 py-2.5">
      <label className="flex items-center gap-2 text-[12px] text-ink-300">
        {ctx.src.kind === 'pems' ? <Database size={14} className="text-cyan-300" /> : <Server size={14} className="text-orange-300" />}
        <select value={sourceKey(ctx.src)} onChange={(e) => onChange(e.target.value)} aria-label="Data source">
          {OPTIONS.map((o) => <option key={o.key} value={o.key}>{o.label}</option>)}
        </select>
      </label>
      {ctx.ready && (
        <span className={`rounded-md px-2 py-0.5 text-[11px] font-medium ring-1 ${synthetic ? 'bg-amber-400/10 text-amber-200 ring-amber-300/30' : 'bg-emerald-400/10 text-emerald-200 ring-emerald-300/25'}`}>{provenanceLabel(ctx.provenance)}</span>
      )}
      {ctx.ready && (
        <label className="flex min-w-[260px] flex-1 items-center gap-3 text-[12px] text-ink-300">
          <span className="num w-36 shrink-0 text-cyan-200">{ctx.timeLabel(ctx.t)}</span>
          <input type="range" min={ctx.tMin} max={ctx.tMax} value={ctx.t} onChange={(e) => ctx.setT(Number(e.target.value))} aria-label="Time" />
        </label>
      )}
      {children}
    </div>
  )
}

export function SourceGate({ ctx, children }: { ctx: SourceCtx; children: ReactNode }) {
  if (ctx.ready) return <>{children}</>
  if (!ctx.error) return <div className="card flex items-center gap-3 p-6 text-ink-300"><Loader2 className="animate-spin" size={18} /> Connecting to the Python API…</div>
  return (
    <div className="card p-6">
      <div className="flex items-start gap-3">
        <CircleAlert className="mt-0.5 text-amber-300" size={20} />
        <div className="text-[13.5px] text-ink-200">
          <div className="font-semibold text-white">This workspace is not ready</div>
          <p className="mt-1 text-ink-300">{ctx.error}</p>
          <ul className="mt-3 list-disc space-y-1 pl-5 text-[12.5px] text-ink-400">
            <li>Start the backend: <code className="num text-cyan-200">cd ml && python api.py</code> (it listens on http://127.0.0.1:8001).</li>
            <li>In <button className="text-cyan-300 underline" onClick={() => go('india')}>India Pilot</button>: upload the CSV (or load the synthetic demo) → build → train FedAvg.</li>
            <li>Hosted on Netlify? Set the API address in <button className="text-cyan-300 underline" onClick={() => go('settings')}>Settings</button>.</li>
            <li>The PeMS08 replay works without the backend: pick it in the source menu.</li>
          </ul>
        </div>
      </div>
    </div>
  )
}
