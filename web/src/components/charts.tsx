// Small dependency-free SVG charts for the command-centre panels (Recharts stays in the original pages).
import { useId, useMemo, useState, type ReactNode } from 'react'

export type SeriesDef = { name: string; color: string; values: (number | null)[]; dashed?: boolean; area?: boolean; width?: number }

export function LineArea({ series, labels, height = 160, yMin, yMax, marker, unit = '', xTicks = 6, bands }: {
  series: SeriesDef[]; labels: string[]; height?: number; yMin?: number; yMax?: number; marker?: number; unit?: string; xTicks?: number
  bands?: { from: number; to: number; color: string; label?: string }[]
}) {
  const id = useId().replace(/:/g, '')
  const [hover, setHover] = useState<number | null>(null)
  const W = 600, H = height, L = 38, R = 8, T = 10, B = 22
  const all = series.flatMap((s) => s.values.filter((v): v is number => v != null && isFinite(v)))
  const lo = yMin ?? Math.min(0, ...all), hi0 = yMax ?? Math.max(1, ...all) * 1.08
  const hi = hi0 <= lo ? lo + 1 : hi0
  const n = Math.max(labels.length, 2)
  const X = (i: number) => L + (i / (n - 1)) * (W - L - R)
  const Y = (v: number) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B)
  const ticks = 4
  const path = (vals: (number | null)[]) => {
    let d = '', pen = false
    vals.forEach((v, i) => { if (v == null || !isFinite(v)) { pen = false; return } d += `${pen ? 'L' : 'M'}${X(i).toFixed(1)},${Y(v).toFixed(1)}`; pen = true })
    return d
  }
  return (
    <div className="relative">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ height }} preserveAspectRatio="none"
        onMouseMove={(e) => { const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect(); const x = ((e.clientX - r.left) / r.width) * W; setHover(Math.max(0, Math.min(n - 1, Math.round(((x - L) / (W - L - R)) * (n - 1))))) }}
        onMouseLeave={() => setHover(null)}>
        <defs>
          {series.map((s, k) => (
            <linearGradient key={k} id={`${id}g${k}`} x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor={s.color} stopOpacity=".35" /><stop offset="1" stopColor={s.color} stopOpacity="0" /></linearGradient>
          ))}
        </defs>
        {bands?.map((b, k) => <rect key={k} x={X(b.from)} y={T} width={Math.max(0, X(b.to) - X(b.from))} height={H - T - B} fill={b.color} />)}
        {Array.from({ length: ticks + 1 }, (_, k) => {
          const v = lo + ((hi - lo) * k) / ticks
          return <g key={k}><line x1={L} x2={W - R} y1={Y(v)} y2={Y(v)} stroke="#ffffff10" /><text x={L - 6} y={Y(v) + 3} textAnchor="end" fontSize="10" fill="#7a87b8">{Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(1)}k` : Math.round(v)}</text></g>
        })}
        {labels.map((l, i) => (i % Math.max(1, Math.ceil(n / xTicks)) === 0 ? <text key={i} x={X(i)} y={H - 6} textAnchor="middle" fontSize="10" fill="#7a87b8">{l}</text> : null))}
        {series.map((s, k) => s.area && (
          <path key={`a${k}`} d={`${path(s.values)}L${X(lastIdx(s.values))},${Y(lo)}L${X(firstIdx(s.values))},${Y(lo)}Z`} fill={`url(#${id}g${k})`} />
        ))}
        {series.map((s, k) => <path key={k} d={path(s.values)} fill="none" stroke={s.color} strokeWidth={s.width ?? 2} strokeDasharray={s.dashed ? '5 4' : undefined} strokeLinejoin="round" vectorEffect="non-scaling-stroke" />)}
        {marker != null && <line x1={X(marker)} x2={X(marker)} y1={T} y2={H - B} stroke="#22d3ee" strokeDasharray="3 3" />}
        {hover != null && <line x1={X(hover)} x2={X(hover)} y1={T} y2={H - B} stroke="#ffffff40" />}
      </svg>
      {hover != null && (
        <div className="pointer-events-none absolute top-1 rounded-lg bg-ink-900/95 px-2.5 py-1.5 text-[11px] ring-1 ring-white/10" style={{ left: `${Math.min(70, (X(hover) / W) * 100)}%` }}>
          <div className="mb-0.5 text-ink-400">{labels[hover]}</div>
          {series.map((s) => s.values[hover] != null && <div key={s.name} className="flex items-center gap-1.5"><span className="h-1.5 w-1.5 rounded-full" style={{ background: s.color }} /><span className="text-ink-300">{s.name}</span><span className="num ml-auto pl-2 text-white">{Number(s.values[hover]).toFixed(1)}{unit}</span></div>)}
        </div>
      )}
      <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-ink-400">
        {series.map((s) => <span key={s.name} className="flex items-center gap-1.5"><span className="inline-block h-0.5 w-3.5 rounded" style={{ background: s.color, opacity: s.dashed ? 0.7 : 1 }} />{s.name}</span>)}
      </div>
    </div>
  )
}
const firstIdx = (v: (number | null)[]) => Math.max(0, v.findIndex((x) => x != null))
const lastIdx = (v: (number | null)[]) => { for (let i = v.length - 1; i >= 0; i--) if (v[i] != null) return i; return 0 }

export function Bars({ groups, series, height = 150, unit = '', max }: { groups: string[]; series: { name: string; color: string; values: number[] }[]; height?: number; unit?: string; max?: number }) {
  const W = 600, H = height, L = 34, B = 22, T = 8
  const hi = max ?? Math.max(1, ...series.flatMap((s) => s.values)) * 1.1
  const gw = (W - L) / groups.length, bw = Math.min(26, (gw * 0.7) / series.length)
  const Y = (v: number) => T + (1 - v / hi) * (H - T - B)
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ height }} preserveAspectRatio="none">
        {[0, 0.5, 1].map((k) => <g key={k}><line x1={L} x2={W} y1={Y(hi * k)} y2={Y(hi * k)} stroke="#ffffff10" /><text x={L - 5} y={Y(hi * k) + 3} fontSize="10" textAnchor="end" fill="#7a87b8">{Math.round(hi * k)}</text></g>)}
        {groups.map((g, i) => (
          <g key={g}>
            {series.map((s, k) => {
              const x = L + i * gw + gw / 2 - (series.length * bw) / 2 + k * bw
              const v = s.values[i] ?? 0
              return <g key={s.name}><rect x={x + 1} y={Y(v)} width={bw - 2} height={Math.max(0, H - B - Y(v))} rx="3" fill={s.color} opacity=".9"><title>{`${s.name} · ${g}: ${v.toFixed(0)}${unit}`}</title></rect></g>
            })}
            <text x={L + i * gw + gw / 2} y={H - 6} textAnchor="middle" fontSize="10.5" fill="#a3aed6">{g}</text>
          </g>
        ))}
      </svg>
      <div className="mt-1 flex flex-wrap gap-3 text-[11px] text-ink-400">{series.map((s) => <span key={s.name} className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-sm" style={{ background: s.color }} />{s.name}</span>)}</div>
    </div>
  )
}

/** Semi-circular gauge, value in [0, max]. */
export function Gauge({ value, max = 100, label, sub, color = '#22d3ee', size = 170 }: { value: number; max?: number; label: ReactNode; sub?: ReactNode; color?: string; size?: number }) {
  const id = useId().replace(/:/g, '')
  const r = 70, cx = 90, cy = 88
  const f = Math.max(0, Math.min(1, value / max))
  const a0 = Math.PI, a1 = Math.PI * (1 - f)
  const p = (a: number) => `${cx + r * Math.cos(a)},${cy - r * Math.sin(a)}`
  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 180 100" style={{ width: size }}>
        <defs><linearGradient id={`${id}gg`} x1="0" x2="1"><stop offset="0" stopColor="#34d399" /><stop offset=".55" stopColor="#fbbf24" /><stop offset="1" stopColor="#f87171" /></linearGradient></defs>
        <path d={`M${p(a0)} A${r},${r} 0 0 1 ${p(0)}`} fill="none" stroke="#ffffff12" strokeWidth="12" strokeLinecap="round" />
        {f > 0.001 && <path d={`M${p(a0)} A${r},${r} 0 0 1 ${p(a1)}`} fill="none" stroke={color} strokeWidth="12" strokeLinecap="round" style={{ filter: `drop-shadow(0 0 6px ${color})` }} />}
        <text x={cx} y={cy - 6} textAnchor="middle" fontSize="21" fontWeight="600" fill="#fff" fontFamily="JetBrains Mono, monospace">{label}</text>
      </svg>
      {sub && <div className="-mt-2 text-center text-[11.5px] text-ink-400">{sub}</div>}
    </div>
  )
}

export function Spark({ values, color = '#22d3ee', height = 34, fill = true }: { values: number[]; color?: string; height?: number; fill?: boolean }) {
  const id = useId().replace(/:/g, '')
  const d = useMemo(() => {
    if (values.length < 2) return ''
    const lo = Math.min(...values), hi = Math.max(...values) || 1
    return values.map((v, i) => `${i ? 'L' : 'M'}${((i / (values.length - 1)) * 100).toFixed(2)},${(28 - ((v - lo) / (hi - lo || 1)) * 24).toFixed(2)}`).join('')
  }, [values])
  return (
    <svg viewBox="0 0 100 30" preserveAspectRatio="none" className="w-full" style={{ height }}>
      <defs><linearGradient id={`${id}s`} x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor={color} stopOpacity=".35" /><stop offset="1" stopColor={color} stopOpacity="0" /></linearGradient></defs>
      {fill && d && <path d={`${d}L100,30L0,30Z`} fill={`url(#${id}s)`} />}
      {d && <path d={d} fill="none" stroke={color} strokeWidth="1.6" vectorEffect="non-scaling-stroke" />}
    </svg>
  )
}

/** Horizontal diverging bars for signed contributions (Shapley factors). */
export function Contributions({ items, unit }: { items: { name: string; value: number }[]; unit: string }) {
  const m = Math.max(1e-9, ...items.map((i) => Math.abs(i.value)))
  return (
    <div className="space-y-2">
      {items.map((it) => (
        <div key={it.name} className="grid grid-cols-[150px_1fr_74px] items-center gap-2 text-[12px]">
          <span className="truncate text-ink-300">{it.name}</span>
          <div className="relative h-3.5 rounded bg-white/[0.04]">
            <div className="absolute inset-y-0 left-1/2 w-px bg-white/20" />
            <div className="absolute inset-y-0 rounded transition-all duration-500" style={{ left: it.value >= 0 ? '50%' : `${50 - (Math.abs(it.value) / m) * 50}%`, width: `${(Math.abs(it.value) / m) * 50}%`, background: it.value >= 0 ? 'linear-gradient(90deg,#f59e0b,#f87171)' : 'linear-gradient(90deg,#22d3ee,#34d399)', boxShadow: it.value >= 0 ? '0 0 10px #f8717155' : '0 0 10px #22d3ee55' }} />
          </div>
          <span className={`num text-right ${it.value >= 0 ? 'text-amber-300' : 'text-cyan-300'}`}>{it.value >= 0 ? '+' : ''}{it.value.toFixed(1)}</span>
        </div>
      ))}
      <div className="text-[10.5px] text-ink-400">{unit}: positive pushes the forecast up (towards congestion), negative pulls it down.</div>
    </div>
  )
}

/** Phase bar for a two-phase cycle with amber/all-red. */
export function PhaseBar({ cycle, green, lost = 10, highlight, label }: { cycle: number; green: number[]; lost?: number; highlight?: number; label?: string }) {
  const amber = 3, red = lost / 2 - amber
  const parts = [
    { w: green[0], c: '#22c55e', t: `N/S ${Math.round(green[0])}s` }, { w: amber, c: '#f59e0b', t: '' }, { w: red, c: '#ef4444', t: '' },
    { w: green[1], c: '#0ea5e9', t: `E/W ${Math.round(green[1])}s` }, { w: amber, c: '#f59e0b', t: '' }, { w: red, c: '#ef4444', t: '' },
  ]
  return (
    <div>
      {label && <div className="mb-1 flex justify-between text-[11px] text-ink-400"><span>{label}</span><span className="num">{Math.round(cycle)} s cycle</span></div>}
      <div className="relative flex h-5 overflow-hidden rounded-md ring-1 ring-white/10">
        {parts.map((p, k) => <div key={k} style={{ width: `${(p.w / cycle) * 100}%`, background: p.c }} className="flex items-center justify-center text-[10px] font-semibold text-ink-950">{p.w > 12 ? p.t : ''}</div>)}
        {highlight != null && <div className="absolute inset-y-0 w-0.5 bg-white shadow-[0_0_8px_#fff]" style={{ left: `${(highlight / cycle) * 100}%` }} />}
      </div>
    </div>
  )
}
