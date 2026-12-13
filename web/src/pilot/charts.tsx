import type { ReactNode } from 'react'

/** Small SVG primitives used by the India Pilot views (no animation on data refresh: nothing flickers). */

export function Heatmap({ rows, cols, values, color, cellTitle, rowLabelWidth = 110, colEvery = 1, height, colHeader, rowMark, maxCell = 22 }: {
  rows: string[]; cols: string[]; values: (number | null)[][]; color: (v: number | null) => string; cellTitle?: (r: number, c: number) => string
  rowLabelWidth?: number; colEvery?: number; height?: number; colHeader?: (c: number) => string | null; rowMark?: (r: number) => string | null; maxCell?: number
}) {
  const W = 900, top = colHeader ? 30 : 20, L = rowLabelWidth
  const cw = (W - L - 6) / Math.max(cols.length, 1)
  const ch = Math.max(5, Math.min(maxCell, ((height ?? rows.length * 16 + top) - top) / Math.max(rows.length, 1)))
  const Ht = top + rows.length * ch + 4
  return (
    <svg viewBox={`0 0 ${W} ${Ht}`} className="block w-full" role="img">
      {colHeader && cols.map((_, c) => { const h = colHeader(c); return h ? <rect key={`h${c}`} x={L + c * cw + 0.5} y={2} width={cw - 1} height={5} rx={1.5} fill={h} /> : null })}
      {cols.map((lab, c) => c % colEvery === 0 && (
        <text key={`c${c}`} x={L + c * cw + cw / 2} y={top - 6} textAnchor="middle" fill="#7a87b8" fontSize={10}>{lab}</text>
      ))}
      {rows.map((lab, r) => (
        <g key={`r${r}`}>
          {rowMark?.(r) && <rect x={0} y={top + r * ch + 1} width={3} height={ch - 2} rx={1} fill={rowMark(r)!} />}
          {ch >= 9 && <text x={L - 6} y={top + r * ch + ch / 2 + 3.5} textAnchor="end" fill="#a3aed6" fontSize={Math.min(11, ch - 1)}>{lab}</text>}
          {values[r].map((v, c) => (
            <rect key={c} x={L + c * cw + 0.5} y={top + r * ch + 0.5} width={Math.max(cw - 1, 0.5)} height={Math.max(ch - 1, 0.5)} rx={Math.min(3, ch / 4)} fill={color(v)}>
              {cellTitle && <title>{cellTitle(r, c)}</title>}
            </rect>
          ))}
        </g>
      ))}
    </svg>
  )
}

/** sequential blue→violet→amber scale for demand */
export function demandColor(v: number | null, lo: number, hi: number) {
  if (v == null) return '#ffffff08'
  const t = Math.max(0, Math.min(1, (v - lo) / Math.max(hi - lo, 1e-9)))
  const stops = [[14, 30, 70], [37, 99, 235], [124, 58, 237], [236, 72, 153], [251, 191, 36]]
  const x = t * (stops.length - 1), i = Math.min(Math.floor(x), stops.length - 2), f = x - i
  const c = stops[i].map((a, k) => Math.round(a + (stops[i + 1][k] - a) * f))
  return `rgb(${c[0]},${c[1]},${c[2]})`
}
/** missing % → green (complete) .. red (empty) */
export function missingColor(v: number | null) {
  if (v == null) return '#ffffff08'
  if (v <= 0) return '#10b98140'
  if (v < 2) return '#a3e63599'
  if (v < 10) return '#fbbf24cc'
  if (v < 50) return '#fb923ccc'
  return '#f87171'
}

export function Gauge({ value, label, sub }: { value: number; label: string; sub?: ReactNode }) {
  const r = 52, c = 2 * Math.PI * r, arc = 0.75, v = Math.max(0, Math.min(100, value)) / 100
  const col = value >= 90 ? '#34d399' : value >= 75 ? '#a3e635' : value >= 60 ? '#fbbf24' : '#f87171'
  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 140 120" className="w-[170px]">
        <defs><linearGradient id="gg" x1="0" x2="1"><stop offset="0" stopColor="#38bdf8" /><stop offset="1" stopColor={col} /></linearGradient></defs>
        <g transform="rotate(135 70 64)">
          <circle cx={70} cy={64} r={r} fill="none" stroke="#ffffff12" strokeWidth={11} strokeDasharray={`${c * arc} ${c}`} strokeLinecap="round" />
          <circle cx={70} cy={64} r={r} fill="none" stroke="url(#gg)" strokeWidth={11} strokeDasharray={`${c * arc * v} ${c}`} strokeLinecap="round" style={{ transition: 'stroke-dasharray .8s ease' }} />
        </g>
        <text x={70} y={66} textAnchor="middle" fill="#fff" fontSize={30} fontWeight={700} style={{ fontFamily: 'JetBrains Mono, monospace' }}>{value.toFixed(0)}</text>
        <text x={70} y={84} textAnchor="middle" fill="#7a87b8" fontSize={10}>out of 100</text>
      </svg>
      <div className="-mt-3 text-[13px] font-semibold text-white">{label}</div>
      {sub && <div className="text-center text-[11.5px] text-ink-400">{sub}</div>}
    </div>
  )
}

export function Bar({ value, max, color, label, right }: { value: number; max: number; color: string; label: ReactNode; right?: ReactNode }) {
  return (
    <div className="flex items-center gap-3 text-[12.5px]">
      <span className="w-40 shrink-0 truncate text-ink-300">{label}</span>
      <div className="relative h-2.5 flex-1 overflow-hidden rounded-full bg-white/5">
        <div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${Math.max(1, (100 * value) / Math.max(max, 1e-9))}%`, background: color, transition: 'width .5s ease' }} />
      </div>
      <span className="num w-24 shrink-0 text-right text-white">{right ?? value}</span>
    </div>
  )
}

export function Sparkline({ values, color, height = 34 }: { values: (number | null)[]; color: string; height?: number }) {
  const vs = values.filter((v): v is number => v != null)
  if (!vs.length) return null
  const lo = Math.min(...vs), hi = Math.max(...vs), W = 200
  const d = values.map((v, i) => (v == null ? '' : `${i ? 'L' : 'M'}${((i / (values.length - 1)) * W).toFixed(1)} ${(height - 3 - ((v - lo) / Math.max(hi - lo, 1e-9)) * (height - 6)).toFixed(1)}`)).join('')
  return (
    <svg viewBox={`0 0 ${W} ${height}`} className="block w-full" preserveAspectRatio="none" style={{ height }}>
      <path d={`${d}L${W} ${height}L0 ${height}Z`} fill={color} opacity={0.12} />
      <path d={d} fill="none" stroke={color} strokeWidth={1.8} vectorEffect="non-scaling-stroke" />
    </svg>
  )
}

export const tooltipStyle = { background: '#0e1530', border: '1px solid #ffffff20', borderRadius: 10, fontSize: 12 }
