import { useMemo, useState, type ReactNode } from 'react'
import type { MapGeo, SensorRow } from './api'
import { zc } from './api'

/** Sensor map for city datasets. With coordinates it is drawn north-up with an equirectangular projection
 *  (longitude scaled by cos(latitude)) and a scale bar; without coordinates it uses the backend layout
 *  (road-graph MDS or a ring) and says so. Corridors, zone regions and junction glyphs are display geometry. */
type Props = {
  sensors: SensorRow[]
  geo?: MapGeo
  zoneNames: string[]
  fill?: (i: number) => string
  size?: (i: number) => number
  pulse?: (i: number) => boolean
  tooltip?: (i: number) => ReactNode
  highlightZone?: number | null
  selected?: string | null
  onSelect?: (id: string) => void
  height?: number
  flowSpeed?: number
  showLabels?: boolean
}
const H = 620, PAD = 56
const DIR: Record<string, [number, number]> = { N: [0, -1], S: [0, 1], E: [1, 0], W: [-1, 0], NE: [0.7, -0.7], NW: [-0.7, -0.7], SE: [0.7, 0.7], SW: [-0.7, 0.7] }

function hull(pts: [number, number][]) {
  if (pts.length < 3) return pts
  const p = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1])
  const cross = (o: number[], a: number[], b: number[]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
  const lo: [number, number][] = [], up: [number, number][] = []
  for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q) }
  for (const q of [...p].reverse()) { while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q) }
  return lo.slice(0, -1).concat(up.slice(0, -1))
}

export function SensorMap({ sensors, geo, zoneNames, fill, size, pulse, tooltip, highlightZone, selected, onSelect, height = 470, flowSpeed = 1, showLabels = true }: Props) {
  const [hover, setHover] = useState<number | null>(null)
  const hasCoords = sensors.length > 0 && sensors.every((s) => s.lat != null && s.lon != null)

  const proj = useMemo(() => {
    let xs: number[], ys: number[]
    let W = 1000
    let kmPerUnit = 0
    if (hasCoords) {
      const lat0 = sensors.reduce((a, s) => a + (s.lat as number), 0) / sensors.length
      const k = Math.cos((lat0 * Math.PI) / 180)
      xs = sensors.map((s) => (s.lon as number) * k)
      ys = sensors.map((s) => -(s.lat as number))
      kmPerUnit = 111.32
    } else {
      xs = sensors.map((s) => s.x)
      ys = sensors.map((s) => 1 - s.y)
    }
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys)
    const span = Math.max(x1 - x0, y1 - y0, 1e-9)
    // fit the canvas to the data's shape (a north-south city gets a tall map, not a letterbox)
    const aspect = Math.max(x1 - x0, span * 0.25) / Math.max(y1 - y0, span * 0.25)
    W = Math.round(Math.min(1100, Math.max(560, (H - 2 * PAD) * aspect + 2 * PAD + 160)))
    const sc = Math.min((W - 2 * PAD) / Math.max(x1 - x0, span * 0.25), (H - 2 * PAD) / Math.max(y1 - y0, span * 0.25))
    const ox = (W - (x1 - x0) * sc) / 2, oy = (H - (y1 - y0) * sc) / 2
    const P = (x: number, y: number): [number, number] => [ox + (x - x0) * sc, oy + (y - y0) * sc]
    const pts = xs.map((x, i) => P(x, ys[i]))
    return { pts, P, sc, kmPerUnit, x0, y0, W }
  }, [sensors, hasCoords])

  // junction glyphs: centre = mean of its detectors; approaches drawn as petals around it
  const junctions = useMemo(() => {
    if (!geo || geo.kind !== 'junctions') return []
    return geo.junctions.map((j) => {
      const c = j.sensors.reduce((a, i) => [a[0] + proj.pts[i][0] / j.sensors.length, a[1] + proj.pts[i][1] / j.sensors.length], [0, 0])
      return { ...j, cx: c[0], cy: c[1] }
    })
  }, [geo, proj])

  // final node positions: petals for junction members, raw position otherwise
  const pos = useMemo(() => {
    const out = proj.pts.map((p) => [...p] as [number, number])
    for (const j of junctions) {
      const n = j.sensors.length
      j.sensors.forEach((i, k) => {
        const a = sensors[i].approach?.toUpperCase() ?? ''
        const d = DIR[a] ?? [Math.cos((2 * Math.PI * k) / n - Math.PI / 2), Math.sin((2 * Math.PI * k) / n - Math.PI / 2)]
        out[i] = [j.cx + d[0] * 17, j.cy + d[1] * 17]
      })
    }
    return out
  }, [proj, junctions, sensors])

  const zones = useMemo(() => {
    const k = zoneNames.length
    return Array.from({ length: k }, (_, z) => {
      const idx = sensors.map((s, i) => (s.zone === z ? i : -1)).filter((i) => i >= 0)
      const pts = idx.map((i) => pos[i])
      const c = pts.reduce((a, p) => [a[0] + p[0] / pts.length, a[1] + p[1] / pts.length], [0, 0])
      const h = hull(pts).map(([x, y]) => [c[0] + (x - c[0]) * 1.08, c[1] + (y - c[1]) * 1.08])
      const top = pts.length ? Math.min(...pts.map((p) => p[1])) : c[1]
      return { z, idx, c, h, top }
    })
  }, [sensors, pos, zoneNames])

  const corridors = useMemo(() => {
    if (!geo) return []
    return geo.corridors.map((c) => {
      const js = junctions.filter((j) => j.zone === c.zone)
      // re-order the junction centres along the backend's order by nearest match
      const path = c.path.map(([x, y]) => {
        let best = js[0], bd = Infinity
        for (const j of js) { const d = (j.x - x) ** 2 + (j.y - y) ** 2; if (d < bd) { bd = d; best = j } }
        return best ? [best.cx, best.cy] : [0, 0]
      })
      return { zone: c.zone, d: path.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' ') }
    })
  }, [geo, junctions])

  // scale bar
  const scale = useMemo(() => {
    if (!hasCoords) return null
    const pxPerKm = proj.sc / proj.kmPerUnit
    const opts = [0.5, 1, 2, 5, 10, 20]
    const km = opts.find((o) => o * pxPerKm > 70) ?? 20
    return { km, px: km * pxPerKm }
  }, [hasCoords, proj])

  const W = proj.W
  // zone labels: push apart vertically when two would overlap
  const labelPos = useMemo(() => {
    const ls = zones.filter((z) => z.idx.length).map((z) => ({ z: z.z, x: z.c[0], y: Math.max(18, z.top - (junctions.length ? 40 : 22)) })).sort((a, b) => a.y - b.y)
    for (let i = 0; i < ls.length; i++) for (let j = 0; j < i; j++) {
      if (Math.abs(ls[i].x - ls[j].x) < 150 && Math.abs(ls[i].y - ls[j].y) < 18) ls[i].y = ls[j].y - 18 < 14 ? ls[j].y + 18 : ls[j].y - 18
    }
    return Object.fromEntries(ls.map((l) => [l.z, l]))
  }, [zones, junctions])
  const dim = (z: number) => highlightZone != null && highlightZone !== z
  const hv = hover
  const dur = `${Math.max(0.35, 1.6 / Math.max(flowSpeed, 0.2))}s`

  return (
    <div className="relative">
      <svg viewBox={`0 0 ${W} ${H}`} style={{ height, width: '100%' }} className="block rounded-xl">
        <defs>
          <pattern id="pm-grid" width="40" height="40" patternUnits="userSpaceOnUse"><path d="M40 0H0V40" fill="none" stroke="#ffffff07" /></pattern>
          <radialGradient id="pm-vign" cx="50%" cy="45%" r="70%"><stop offset="0" stopColor="#0f1a3a" /><stop offset="1" stopColor="#050816" /></radialGradient>
          <filter id="pm-glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="6" /></filter>
          <filter id="pm-soft" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="14" /></filter>
        </defs>
        <rect width={W} height={H} fill="url(#pm-vign)" />
        <rect width={W} height={H} fill="url(#pm-grid)" />

        {/* zone regions */}
        {zones.map(({ z, h, c }) => h.length >= 3 ? (
          <g key={`zr${z}`} opacity={dim(z) ? 0.25 : 1}>
            <polygon points={h.map((p) => p.join(',')).join(' ')} fill={zc(z)} opacity={0.12} stroke={zc(z)} strokeWidth={70} strokeLinejoin="round" strokeOpacity={0.1} filter="url(#pm-soft)" />
            <polygon points={h.map((p) => p.join(',')).join(' ')} fill="none" stroke={zc(z)} strokeOpacity={0.35} strokeWidth={1.2} strokeDasharray="4 6" strokeLinejoin="round" />
          </g>
        ) : <circle key={`zr${z}`} cx={c[0]} cy={c[1]} r={46} fill={zc(z)} opacity={dim(z) ? 0.04 : 0.1} />)}

        {/* road graph / nearest-neighbour links */}
        {geo && (geo.kind === 'road_graph' || geo.kind === 'nearest') && geo.edges.map(([a, b], i) => (
          <line key={`e${i}`} x1={pos[a][0]} y1={pos[a][1]} x2={pos[b][0]} y2={pos[b][1]} stroke={zc(sensors[a].zone)} strokeOpacity={dim(sensors[a].zone) ? 0.06 : 0.28} strokeWidth={1.6} />
        ))}

        {/* corridors with animated traffic */}
        {corridors.map((c) => (
          <g key={`c${c.zone}`} opacity={dim(c.zone) ? 0.2 : 1}>
            <path d={c.d} fill="none" stroke={zc(c.zone)} strokeWidth={14} strokeOpacity={0.35} strokeLinecap="round" strokeLinejoin="round" filter="url(#pm-glow)" />
            <path d={c.d} fill="none" stroke="#0b1330" strokeWidth={9} strokeLinecap="round" strokeLinejoin="round" />
            <path d={c.d} fill="none" stroke={zc(c.zone)} strokeWidth={2.2} strokeOpacity={0.9} strokeLinecap="round" strokeDasharray="2 10" style={{ animation: `dash ${dur} linear infinite` }} />
          </g>
        ))}

        {/* junction hubs */}
        {junctions.map((j) => (
          <g key={`j${j.id}`} opacity={dim(j.zone) ? 0.25 : 1}>
            <circle cx={j.cx} cy={j.cy} r={26} fill="#0b1330" stroke={zc(j.zone)} strokeOpacity={0.5} strokeWidth={1.5} />
            <path d={`M${j.cx - 17} ${j.cy}H${j.cx + 17}M${j.cx} ${j.cy - 17}V${j.cy + 17}`} stroke="#ffffff22" strokeWidth={5} strokeLinecap="round" />
          </g>
        ))}

        {/* sensors */}
        {sensors.map((s, i) => {
          const r = size ? size(i) : junctions.length ? 6.5 : sensors.length > 100 ? 4.5 : 7
          const isSel = selected === s.id, isHov = hover === i
          const col = fill ? fill(i) : zc(s.zone)
          return (
            <g key={s.id} opacity={dim(s.zone) ? 0.25 : 1} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}
              onClick={() => onSelect?.(s.id)} style={{ cursor: onSelect ? 'pointer' : 'default' }}>
              {pulse?.(i) && <circle cx={pos[i][0]} cy={pos[i][1]} r={14} fill="none" stroke={col} className="pulse" />}
              {(isSel || isHov) && <circle cx={pos[i][0]} cy={pos[i][1]} r={r + 7} fill={col} opacity={0.25} />}
              <circle cx={pos[i][0]} cy={pos[i][1]} r={isSel ? r + 2.5 : r} fill={col} stroke={isSel ? '#fff' : '#050816'} strokeWidth={isSel ? 2.5 : 1.5} />
            </g>
          )
        })}

        {/* labels */}
        {showLabels && junctions.length > 0 && junctions.length <= 24 && junctions.map((j) => (
          <text key={`jl${j.id}`} x={j.cx} y={j.cy + 42} textAnchor="middle" fill="#cdd5f3" fontSize={11.5} fontWeight={600} opacity={dim(j.zone) ? 0.2 : 0.85} style={{ paintOrder: 'stroke', stroke: '#050816', strokeWidth: 4 }}>
            {j.id.replace(/^[A-Z]+-/, '')}
          </text>
        ))}
        {showLabels && zones.map(({ z, idx }) => idx.length > 0 && labelPos[z] && (
          <text key={`zl${z}`} x={Math.min(W - 70, Math.max(70, labelPos[z].x))} y={labelPos[z].y} textAnchor="middle" fill={zc(z)} fontSize={15} fontWeight={700} opacity={dim(z) ? 0.25 : 0.95}
            style={{ fontFamily: 'Space Grotesk, Inter, sans-serif', paintOrder: 'stroke', stroke: '#050816', strokeWidth: 5 }}>
            {zoneNames[z]}
          </text>
        ))}

        {/* compass + scale */}
        {hasCoords && (
          <g transform={`translate(${W - 46},46)`} opacity={0.75}>
            <circle r={18} fill="#0b1330" stroke="#ffffff25" />
            <path d="M0 -13L5 3L0 0L-5 3Z" fill="#7dd3fc" />
            <text y={-22} textAnchor="middle" fill="#a3aed6" fontSize={10} fontWeight={700}>N</text>
          </g>
        )}
        {scale && (
          <g transform={`translate(${PAD - 20},${H - 26})`} opacity={0.8}>
            <path d={`M0 0V6H${scale.px}V0`} fill="none" stroke="#a3aed6" strokeWidth={1.5} />
            <text x={scale.px / 2} y={-5} textAnchor="middle" fill="#a3aed6" fontSize={10.5}>{scale.km} km</text>
          </g>
        )}
      </svg>
      {hv !== null && (
        <div className="pointer-events-none absolute left-3 top-3 max-w-[280px] rounded-xl border border-white/10 bg-ink-900/95 px-3 py-2 text-[12px] shadow-2xl">
          <div className="font-semibold text-white">{sensors[hv].id}</div>
          <div className="text-ink-400">{zoneNames[sensors[hv].zone]}{sensors[hv].junction ? ` · junction ${sensors[hv].junction}` : ''}{sensors[hv].approach ? ` · ${sensors[hv].approach}-bound approach` : ''}</div>
          {tooltip ? tooltip(hv) : <div className="text-ink-300">Mean <span className="num text-white">{sensors[hv].mean}</span> · p95 <span className="num text-white">{sensors[hv].p95}</span> · coverage <span className="num text-white">{(sensors[hv].coverage * 100).toFixed(1)}%</span></div>}
          {sensors[hv].lat != null && <div className="num text-[11px] text-ink-400">{sensors[hv].lat?.toFixed(4)}°N {sensors[hv].lon?.toFixed(4)}°E</div>}
        </div>
      )}
      <div className="pointer-events-none absolute bottom-2 right-3 rounded-lg bg-ink-900/80 px-2.5 py-1 text-[10.5px] text-ink-400">
        {hasCoords ? 'North-up, from the coordinates in the file' : geo?.kind === 'road_graph' ? 'Layout from road-network distances (no GPS)' : 'Schematic layout: no coordinates in the file'}
        {geo?.kind === 'junctions' ? ' · corridors are drawn between junction centres' : ''}
      </div>
    </div>
  )
}
