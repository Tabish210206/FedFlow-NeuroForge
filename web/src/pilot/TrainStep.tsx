import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import { CheckCircle2, CircleDashed, Cpu, Loader2, Lock, Play, Radio, Server, ShieldCheck, Square, XCircle, Zap } from 'lucide-react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, Area, AreaChart } from 'recharts'
import { Badge, Button, Card, Slider, Toggle } from '../ui'
import { bytes, fmt, zc, type JobEvent } from './api'
import { usePilot } from './store'
import { tooltipStyle } from './charts'

const METHOD_LABEL: Record<string, string> = { fedavg: 'FedAvg', fedprox: 'FedProx', local: 'Local-only', central: 'Centralised' }
const METHOD_COLOR: Record<string, string> = { fedavg: '#38bdf8', fedprox: '#a78bfa', local: '#94a3b8', central: '#f87171' }
const STAGES = [
  { k: 'broadcast', t: 'Broadcast', d: 'global model → every online zone', icon: Radio },
  { k: 'train', t: 'Local training', d: 'each zone, on its own private data', icon: Cpu },
  { k: 'protect', t: 'Clip & protect', d: 'bound the update, optional DP noise', icon: ShieldCheck },
  { k: 'agg', t: 'Secure aggregation', d: 'pairwise masks cancel in the sum', icon: Lock },
  { k: 'update', t: 'Global update', d: 'new model, validated on held-out days', icon: Zap },
] as const

type Cfg = { model: string; rounds: number; local_steps: number; dropout: number; clip: number; noise: number; secure_agg: boolean; mu: number; pace: boolean }
const DEFAULT: Cfg = { model: 'gru', rounds: 15, local_steps: 25, dropout: 0, clip: 0, noise: 0, secure_agg: true, mu: 0.01, pace: true }

export function TrainStep() {
  const p = usePilot()
  const s = p.sum!
  const job = p.job
  const bench = s.kind === 'benchmark'
  const [c, setC] = useState<Cfg>(() => {
    try { return { ...DEFAULT, ...JSON.parse(localStorage.getItem('fedflow.traincfg') || '{}') } } catch { return DEFAULT }
  })
  const set = <K extends keyof Cfg>(k: K, v: Cfg[K]) => setC((o) => { const n = { ...o, [k]: v }; try { localStorage.setItem('fedflow.traincfg', JSON.stringify(n)) } catch { /* storage unavailable */ } return n })
  const running = job?.status === 'running' || job?.status === 'queued'
  const start = () => p.run(() => p.startTraining({ model: c.model, rounds: Math.min(c.rounds, bench ? 30 : 60), local_steps: c.local_steps, dropout: c.dropout / 100, clip: c.clip, noise: c.clip > 0 ? c.noise : 0, secure_agg: c.secure_agg, mu: c.mu, pace_ms: c.pace ? 650 : 0 }))

  return (
    <div className="space-y-5">
      <div className="grid gap-5 xl:grid-cols-[380px_1fr]">
        <Card title="Training configuration" subtitle="Runs the Python engine (fedflow/fl.py) on this workspace: FedAvg and FedProx, then local-only and centralised baselines on the same split.">
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-2 text-[12.5px]"><span className="text-ink-300">Model</span>
              <select value={c.model} onChange={(e) => set('model', e.target.value)} disabled={running}><option value="gru">GRU · 3.7k parameters</option><option value="mlp">Edge MLP · 3.2k parameters</option></select></div>
            <Slider label="Communication rounds" value={c.rounds} min={3} max={bench ? 30 : 60} step={1} onChange={(v) => set('rounds', v)} disabled={running} />
            <Slider label="Local steps per round" value={c.local_steps} min={5} max={100} step={5} onChange={(v) => set('local_steps', v)} disabled={running} />
            <Slider label="Zones offline per round (dropout)" value={c.dropout} min={0} max={60} step={5} onChange={(v) => set('dropout', v)} format={(v) => `${v}%`} disabled={running} />
            <Slider label="Update clipping norm" value={c.clip} min={0} max={20} step={0.5} onChange={(v) => set('clip', v)} format={(v) => (v ? String(v) : 'off')} disabled={running} />
            <Slider label="DP noise multiplier σ" value={c.noise} min={0} max={2} step={0.1} onChange={(v) => set('noise', v)} format={(v) => (v && c.clip ? String(v) : 'off')} disabled={running || c.clip === 0} />
            <Slider label="FedProx μ" value={c.mu} min={0} max={0.2} step={0.01} onChange={(v) => set('mu', v)} disabled={running} />
            <Toggle label="Secure aggregation" hint="Pairwise masks: the aggregator only sees the sum" checked={c.secure_agg} onChange={(v) => set('secure_agg', v)} disabled={running} />
            <Toggle label="Demo pacing" hint="The engine pauses 0.65 s between rounds so every stage can be followed. Results are identical; pauses are not counted in durations." checked={c.pace} onChange={(v) => set('pace', v)} disabled={running} />
            <div className="flex gap-2 pt-1">
              <Button onClick={start} disabled={running || !!p.busy} className="flex-1"><Play size={15} /> Start federated training</Button>
              <Button variant="danger" onClick={() => p.cancel()} disabled={!running}><Square size={14} /></Button>
            </div>
            {s.last_run && !job && <p className="text-[11.5px] text-ink-400">Last completed run: {s.last_run.finished_at}{s.last_run.restored ? ' (restored from disk after an API restart)' : ''} · FedAvg MAE {fmt(s.last_run.fedavg_mae)}</p>}
          </div>
        </Card>
        <LivePanel />
      </div>
      {job && <LiveCharts />}
    </div>
  )
}

/** Everything derived from the event stream. Pure function of the events: re-running it on every poll changes numbers, never the DOM structure. */
function useRun() {
  const { job, sum } = usePilot()
  return useMemo(() => {
    const ev = job?.events ?? []
    const k = sum?.zones?.length ?? 0
    const start = ev.find((e) => e.type === 'start')
    const methods = (start?.methods ?? (job?.config.methods as string[] | undefined) ?? ['fedavg', 'fedprox', 'local', 'central']) as string[]
    const done: Record<string, number> = {}
    ev.filter((e) => e.type === 'method_done').forEach((e) => (done[e.method!] = e.mae!))
    const phase = [...ev].reverse().find((e) => e.type === 'phase')
    const cur = phase?.method ?? null
    const rounds: Record<string, JobEvent[]> = {}
    const clientLoss: Record<string, Record<number, Record<number, number>>> = {}
    const offline: Record<string, Record<number, number[]>> = {}
    for (const e of ev) {
      if (!e.method) continue
      if (e.type === 'round_end') (rounds[e.method] ??= []).push(e)
      if (e.type === 'client_done') ((clientLoss[e.method] ??= {})[e.round!] ??= {})[e.client!] = e.loss!
      if (e.type === 'round_start') (offline[e.method] ??= {})[e.round!] = e.offline ?? []
    }
    const lastStart = [...ev].reverse().find((e) => e.type === 'round_start' && e.method === cur)
    const curRound = lastStart?.round ?? 0
    const curClients = ev.filter((e) => e.type === 'client_done' && e.method === cur && e.round === curRound)
    const totalRounds = Number(job?.config.rounds ?? 0)
    const fedMethods = methods.filter((m) => m === 'fedavg' || m === 'fedprox')
    const unitsTotal = fedMethods.length * totalRounds + methods.filter((m) => m === 'local' || m === 'central').length * Math.max(2, totalRounds / 3)
    const unitsDone = fedMethods.reduce((a, m) => a + (rounds[m]?.length ?? 0), 0) + methods.filter((m) => (m === 'local' || m === 'central') && done[m] != null).length * Math.max(2, totalRounds / 3)
    const pct = job?.status === 'done' ? 100 : unitsTotal ? Math.min(99, (100 * unitsDone) / unitsTotal) : 0
    const tail = [...ev].reverse().find((e) => e.method === cur && ['round_start', 'client_done', 'aggregated', 'round_end'].includes(e.type))
    return { ev, k, methods, done, cur, rounds, clientLoss, offline, curRound, curClients, totalRounds, pct, tail, params: start?.params }
  }, [job, sum])
}

function LivePanel() {
  const { job, sum } = usePilot()
  const R = useRun()
  const zones = sum!.zones!
  const isFed = R.cur === 'fedavg' || R.cur === 'fedprox'
  const live = job?.status === 'running' || job?.status === 'queued'
  // stage choreography: replays the five stages of each finished round (events arrive faster than the eye)
  const [stage, setStage] = useState(-1)
  const key = `${R.cur}-${R.curRound}`
  const timers = useRef<number[]>([])
  useEffect(() => {
    timers.current.forEach(clearTimeout); timers.current = []
    if (!live || !isFed) { setStage(-1); return }
    STAGES.forEach((_, i) => timers.current.push(window.setTimeout(() => setStage(i), i * 130)))
    return () => timers.current.forEach(clearTimeout)
  }, [key, live, isFed])

  if (!job) return (
    <Card title="Live federated training" subtitle="Press Start. Every round streams real events from the Python engine: which zones are online, each zone's loss and update size, the secure sum and the validation error.">
      <EmptyTopology zones={zones.map((z) => z.name)} />
    </Card>
  )
  const status = { running: <Badge tone="brand"><Loader2 size={11} className="animate-spin" /> running</Badge>, queued: <Badge>queued</Badge>, done: <Badge tone="good"><CheckCircle2 size={11} /> completed</Badge>, failed: <Badge tone="bad"><XCircle size={11} /> failed</Badge>, cancelled: <Badge tone="warn">cancelled</Badge> }[job.status]
  const lastEnd = R.rounds[R.cur ?? '']?.slice(-1)[0]
  return (
    <Card title={<span className="flex items-center gap-2">Live federated training {status}</span>} subtitle={`${METHOD_LABEL[R.cur ?? ''] ?? 'Preparing'} · round ${R.curRound}/${R.totalRounds} · ${fmt(job.elapsed_s, 1)} s · ${R.params ? `${R.params.toLocaleString()} parameters` : ''}`}>
      {job.status === 'failed' && <div className="mb-3 rounded-xl bg-red-500/10 px-3 py-2 text-[12.5px] text-red-200 ring-1 ring-red-400/20"><b>Training failed.</b> {job.error}. No results were produced.</div>}
      <div className="mb-4">
        <div className="mb-1.5 flex justify-between text-[11.5px] text-ink-400"><span>Overall progress</span><span className="num text-white">{R.pct.toFixed(0)}%</span></div>
        <div className="h-2 overflow-hidden rounded-full bg-white/5"><div className="h-full rounded-full bg-gradient-to-r from-sky-400 via-violet-400 to-emerald-400" style={{ width: `${R.pct}%`, transition: 'width .5s ease' }} /></div>
        <div className="mt-3 grid grid-cols-2 gap-2 md:grid-cols-4">
          {R.methods.map((m) => {
            const isCur = R.cur === m && live, d = R.done[m]
            return (
              <div key={m} className={`rounded-xl px-3 py-2 ring-1 transition ${isCur ? 'bg-sky-400/10 ring-sky-400/40' : d != null ? 'bg-emerald-400/[0.06] ring-emerald-400/20' : 'bg-white/[0.02] ring-white/5'}`}>
                <div className="flex items-center gap-1.5 text-[12px] font-semibold text-white">{d != null ? <CheckCircle2 size={13} className="text-emerald-300" /> : isCur ? <Loader2 size={13} className="animate-spin text-sky-300" /> : <CircleDashed size={13} className="text-ink-400" />}{METHOD_LABEL[m]}</div>
                <div className="num mt-0.5 text-[11.5px] text-ink-400">{d != null ? `test MAE ${fmt(d)}` : (m === 'fedavg' || m === 'fedprox') ? `${R.rounds[m]?.length ?? 0}/${R.totalRounds} rounds` : m === 'local' ? 'each zone alone' : 'pooled raw data'}</div>
              </div>
            )
          })}
        </div>
      </div>
      <div className="grid gap-4 lg:grid-cols-[1fr_250px]">
        <Topology zones={zones.map((z) => z.name)} R={R} stage={stage} live={live} secure={Boolean(job.config.secure_agg)} />
        <div className="space-y-2">
          {STAGES.map((st, i) => {
            const on = stage === i, past = stage > i
            return (
              <div key={st.k} className={`flex items-start gap-2.5 rounded-xl px-3 py-2 ring-1 transition-all duration-200 ${on ? 'bg-sky-400/15 ring-sky-400/50 shadow-[0_0_24px_-8px_#38bdf8]' : past ? 'bg-white/[0.03] ring-emerald-400/20' : 'bg-white/[0.02] ring-white/5'}`}>
                <st.icon size={16} className={`mt-0.5 shrink-0 ${on ? 'text-sky-300' : past ? 'text-emerald-300' : 'text-ink-400'}`} />
                <div><div className={`text-[12.5px] font-semibold ${on ? 'text-white' : 'text-ink-200'}`}>{i + 1}. {st.t}</div><div className="text-[11px] leading-snug text-ink-400">{st.d}</div></div>
              </div>
            )
          })}
          <div className="grid grid-cols-2 gap-2 pt-1 text-[11.5px]">
            <div className="rounded-xl bg-white/[0.03] p-2 ring-1 ring-white/5"><div className="text-ink-400">Val MAE</div><div className="num text-[16px] text-white">{fmt(lastEnd?.val_mae)}</div></div>
            <div className="rounded-xl bg-white/[0.03] p-2 ring-1 ring-white/5"><div className="text-ink-400">Uplink</div><div className="num text-[16px] text-white">{lastEnd ? bytes(lastEnd.bytes_up ?? 0) : '–'}</div></div>
          </div>
        </div>
      </div>
    </Card>
  )
}

/** CSS-driven packet (starts when the element mounts, unlike SVG SMIL elements inserted later) */
const mv = (x0: number, y0: number, x1: number, y1: number, dur: string, delay: string) =>
  ({ '--x0': `${x0}px`, '--y0': `${y0}px`, '--x1': `${x1}px`, '--y1': `${y1}px`, animation: `tp-move ${dur} ease-in-out ${delay} both` }) as CSSProperties

function EmptyTopology({ zones }: { zones: string[] }) {
  return <Topology zones={zones} R={null} stage={-1} live={false} secure />
}

function Topology({ zones, R, stage, live, secure }: { zones: string[]; R: ReturnType<typeof useRun> | null; stage: number; live: boolean; secure: boolean }) {
  const W = 640, H = 400, cx = W / 2, cy = H / 2 + 6, rx = 250, ry = 150
  const n = zones.length
  const pos = zones.map((_, i) => { const a = (i / n) * Math.PI * 2 - Math.PI / 2; return [cx + rx * Math.cos(a), cy + ry * Math.sin(a)] })
  const curRound = R?.curRound ?? 0
  const off = (R?.cur && R.offline[R.cur]?.[curRound]) || []
  const losses = (R?.cur && R.clientLoss[R.cur]?.[curRound]) || {}
  const rkey = `${R?.cur}-${curRound}`
  const fed = R?.cur === 'fedavg' || R?.cur === 'fedprox'
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-xl" style={{ background: 'radial-gradient(circle at 50% 50%, #12204a 0%, #050816 70%)' }}>
      <defs>
        <radialGradient id="tp-core"><stop offset="0" stopColor="#38bdf8" stopOpacity=".45" /><stop offset="1" stopColor="#38bdf8" stopOpacity="0" /></radialGradient>
        <filter id="tp-glow"><feGaussianBlur stdDeviation="3" /></filter>
      </defs>
      <circle cx={cx} cy={cy} r={120} fill="url(#tp-core)" opacity={live ? 1 : 0.5} />
      {[60, 95].map((r) => <ellipse key={r} cx={cx} cy={cy} rx={r * 1.6} ry={r} fill="none" stroke="#ffffff08" />)}
      {pos.map(([x, y], i) => {
        const o = off.includes(i)
        return (
          <g key={`l${i}`}>
            <line x1={cx} y1={cy} x2={x} y2={y} stroke={o ? '#334155' : zc(i)} strokeOpacity={o ? 0.35 : 0.35} strokeWidth={o ? 1.2 : 2} strokeDasharray={o ? '3 7' : undefined} />
            {live && fed && !o && (
              // keyed by round: the packet animation plays once per round and is never restarted by polling
              <g key={rkey}>
                <circle r={4.5} fill="#e0f2fe" filter="url(#tp-glow)" style={mv(cx, cy, x, y, '0.38s', '0s')} />
                <circle r={5.5} fill={zc(i)} style={mv(x, y, cx, cy, '0.55s', '0.34s')} />
              </g>
            )}
          </g>
        )
      })}
      <g>
        <circle cx={cx} cy={cy} r={54} fill="#0b1330" stroke={stage === 3 ? '#a78bfa' : '#38bdf8'} strokeWidth={2.5} style={{ transition: 'stroke .2s' }} />
        {live && <circle cx={cx} cy={cy} r={63} fill="none" stroke="#a78bfa" strokeWidth={3} strokeDasharray="40 300" className="spin" />}
        <foreignObject x={cx - 13} y={cy - 34} width={26} height={26}><Server size={26} color="#7dd3fc" /></foreignObject>
        <text x={cx} y={cy + 8} textAnchor="middle" fill="#fff" fontSize={12} fontWeight={700}>Aggregator</text>
        <text x={cx} y={cy + 22} textAnchor="middle" fill="#7a87b8" fontSize={9.5}>{secure ? 'masked sum only' : 'raw updates'}</text>
      </g>
      {pos.map(([x, y], i) => {
        const o = off.includes(i), l = losses[i]
        return (
          <g key={`n${i}`} opacity={o ? 0.45 : 1}>
            {live && fed && !o && l == null && <circle cx={x} cy={y} r={14} fill="none" stroke={zc(i)} className="pulse" />}
            <rect x={x - 64} y={y - 25} width={128} height={50} rx={13} fill="#0b1330" stroke={zc(i)} strokeWidth={2} />
            <text x={x} y={y - 6} textAnchor="middle" fill="#fff" fontSize={11.5} fontWeight={700}>{zones[i].length > 18 ? zones[i].slice(0, 17) + '…' : zones[i]}</text>
            <text x={x} y={y + 11} textAnchor="middle" fill={o ? '#94a3b8' : l != null ? '#a7f3d0' : '#7a87b8'} fontSize={10} className="num">{o ? 'offline this round' : l != null ? `loss ${l.toFixed(3)}` : R ? (live && fed ? 'training locally…' : 'idle') : 'private data'}</text>
            <g transform={`translate(${x + 52},${y - 31})`}><circle r={9} fill="#0e1530" stroke="#34d39966" /><text y={3.5} textAnchor="middle" fontSize={9}>🔒</text></g>
          </g>
        )
      })}
      <text x={12} y={H - 10} fill="#7a87b8" fontSize={10}>{R ? `Real events from the Python engine · round ${curRound} · ${R.cur ? METHOD_LABEL[R.cur] : ''}` : 'Each box is one federated client (zone). Raw data stays inside it.'}</text>
    </svg>
  )
}

function LiveCharts() {
  const { sum } = usePilot()
  const R = useRun()
  const zones = sum!.zones!
  const fedM = ['fedavg', 'fedprox'].filter((m) => R.methods.includes(m))
  const n = R.totalRounds
  const conv = Array.from({ length: n }, (_, i) => {
    const row: Record<string, number | null> = { round: i + 1 }
    fedM.forEach((m) => { const e = R.rounds[m]?.[i]; row[`${m}_mae`] = e?.val_mae ?? null; row[`${m}_loss`] = e?.loss ?? null; row[`${m}_bytes`] = e ? (e.bytes_up ?? 0) / 1024 : null })
    return row
  })
  const strip = R.cur && (R.cur === 'fedavg' || R.cur === 'fedprox') ? R.cur : fedM.filter((m) => R.rounds[m]?.length).slice(-1)[0]
  const L = strip ? R.clientLoss[strip] ?? {} : {}
  const allL = Object.values(L).flatMap((r) => Object.values(r))
  const pos = allL.filter((v) => v > 0)
  const lo = Math.log(Math.min(...pos, 1)), hi = Math.log(Math.max(...pos, 1e-6))
  const log = R.ev.slice(-14)

  return (
    <div className="grid gap-5 xl:grid-cols-3">
      <Card title="Validation error per round" subtitle="MAE of the global model on the validation days after each round (lower is better).">
        <div className="h-56">
          <ResponsiveContainer>
            <LineChart data={conv} margin={{ left: -10, right: 8, top: 6 }}>
              <CartesianGrid vertical={false} /><XAxis dataKey="round" tickLine={false} axisLine={false} /><YAxis tickLine={false} axisLine={false} width={44} domain={['auto', 'auto']} />
              <Tooltip contentStyle={tooltipStyle} formatter={(v) => fmt(Number(v), 3)} /><Legend />
              {fedM.map((m) => <Line key={m} isAnimationActive={false} type="monotone" dataKey={`${m}_mae`} name={METHOD_LABEL[m]} stroke={METHOD_COLOR[m]} strokeWidth={2.4} dot={{ r: 2.5 }} connectNulls={false} />)}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>
      <Card title="Mean local training loss" subtitle="Average Huber loss across the zones that trained in each round.">
        <div className="h-56">
          <ResponsiveContainer>
            <LineChart data={conv} margin={{ left: -10, right: 8, top: 6 }}>
              <CartesianGrid vertical={false} /><XAxis dataKey="round" tickLine={false} axisLine={false} /><YAxis tickLine={false} axisLine={false} width={44} domain={['auto', 'auto']} />
              <Tooltip contentStyle={tooltipStyle} formatter={(v) => fmt(Number(v), 4)} /><Legend />
              {fedM.map((m) => <Line key={m} isAnimationActive={false} type="monotone" dataKey={`${m}_loss`} name={METHOD_LABEL[m]} stroke={METHOD_COLOR[m]} strokeWidth={2} dot={false} strokeDasharray={m === 'fedprox' ? '5 3' : undefined} />)}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>
      <Card title="Communication (uplink)" subtitle="Cumulative model-update bytes sent by the zones. Raw readings sent: 0.">
        <div className="h-56">
          <ResponsiveContainer>
            <AreaChart data={conv} margin={{ left: -6, right: 8, top: 6 }}>
              <defs>{fedM.map((m) => <linearGradient key={m} id={`tb-${m}`} x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor={METHOD_COLOR[m]} stopOpacity={0.4} /><stop offset="1" stopColor={METHOD_COLOR[m]} stopOpacity={0} /></linearGradient>)}</defs>
              <CartesianGrid vertical={false} /><XAxis dataKey="round" tickLine={false} axisLine={false} /><YAxis tickLine={false} axisLine={false} width={62} tickFormatter={(v) => `${Math.round(Number(v))} KB`} />
              <Tooltip contentStyle={tooltipStyle} formatter={(v) => `${fmt(Number(v), 1)} KB`} /><Legend />
              {fedM.map((m) => <Area key={m} isAnimationActive={false} type="monotone" dataKey={`${m}_bytes`} name={METHOD_LABEL[m]} stroke={METHOD_COLOR[m]} fill={`url(#tb-${m})`} strokeWidth={2} />)}
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </Card>
      <Card className="xl:col-span-2" title={`Round timeline · ${strip ? METHOD_LABEL[strip] : ''}`} subtitle="Each cell is one zone in one round, coloured by its local loss (log scale: green = low). Grey = offline (dropout). Every round stays visible.">
        <div className="overflow-x-auto">
          <svg viewBox={`0 0 ${150 + n * 34} ${24 + zones.length * 26}`} className="w-full min-w-[520px]">
            {Array.from({ length: n }, (_, r) => <text key={r} x={150 + r * 34 + 15} y={14} textAnchor="middle" fill="#7a87b8" fontSize={10}>{r + 1}</text>)}
            {zones.map((z, i) => (
              <g key={z.zone}>
                <circle cx={10} cy={24 + i * 26 + 11} r={4} fill={zc(i)} />
                <text x={20} y={24 + i * 26 + 15} fill="#cdd5f3" fontSize={11}>{z.name.length > 20 ? z.name.slice(0, 19) + '…' : z.name}</text>
                {Array.from({ length: n }, (_, r) => {
                  const v = L[r + 1]?.[i], o = strip && R.offline[strip]?.[r + 1]?.includes(i)
                  const t = v == null || v <= 0 ? 0 : (Math.log(v) - lo) / Math.max(hi - lo, 1e-9)
                  return <rect key={r} x={150 + r * 34} y={24 + i * 26} width={30} height={22} rx={5}
                    fill={o ? '#334155' : v == null ? '#ffffff08' : `hsl(${150 - t * 140} 80% ${45 + (1 - t) * 10}%)`} opacity={v == null && !o ? 1 : 0.9}><title>{`${z.name} · round ${r + 1}: ${o ? 'offline' : v == null ? 'pending' : `loss ${v.toFixed(4)}`}`}</title></rect>
                })}
              </g>
            ))}
          </svg>
        </div>
      </Card>
      <Card title="Engine event stream" subtitle="Last events received from the backend job.">
        <div className="num h-[220px] overflow-hidden rounded-xl bg-black/40 p-3 text-[11px] leading-[1.55] text-ink-300 ring-1 ring-white/5">
          {log.map((e) => <div key={e.seq} className="truncate"><span className="text-ink-400">{e.t.toFixed(1).padStart(5, ' ')}s</span> <span style={{ color: METHOD_COLOR[e.method ?? ''] ?? '#cdd5f3' }}>{e.method ? METHOD_LABEL[e.method] : 'job'}</span> {describe(e, zones.map((z) => z.name))}</div>)}
        </div>
      </Card>
    </div>
  )
}

function describe(e: JobEvent, names: string[]) {
  switch (e.type) {
    case 'start': return `start · ${e.methods?.join(', ')} · ${e.params?.toLocaleString()} params`
    case 'phase': return `phase → ${e.label}`
    case 'round_start': return `round ${e.round} · broadcast to ${e.clients?.length} zones${e.offline?.length ? ` · ${e.offline.length} offline` : ''}`
    case 'client_done': return `round ${e.round} · ${names[e.client!] ?? e.client} loss ${e.loss?.toFixed(4)} |Δ| ${e.update_norm?.toFixed(2)}${e.clipped ? ' clipped' : ''}`
    case 'aggregated': return `round ${e.round} · ${e.secure_agg ? 'secure sum (masks cancelled)' : 'plain sum'} of ${e.clients?.length} updates`
    case 'round_end': return `round ${e.round} · val MAE ${e.val_mae?.toFixed(3)} · uplink ${bytes(e.bytes_up ?? 0)}`
    case 'method_done': return `done · test MAE ${e.mae?.toFixed(3)}`
    case 'done': return 'all methods finished · results saved'
    case 'failed': return `FAILED: ${e.error}`
    default: return e.type
  }
}
