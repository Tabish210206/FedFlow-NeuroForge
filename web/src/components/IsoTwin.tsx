// Isometric digital twin of a signalised four-way junction, drawn on a canvas (no 3D library needed).
//
// What is data-driven: arrival rate per approach (vph from the replayed sensors or the model forecast), the signal
// plan (cycle and green split from the adaptive optimiser or the fixed plan), the congestion colour of each flow
// path (forecast flow / the sensor's normal peak) and the incident placed by the what-if simulator.
// What is illustrative: the street geometry, buildings, vehicle types and pedestrians. Vehicles follow a simple
// car-following rule and stop at red; the queues you see emerge from the arrivals and the signal plan.
import { useEffect, useRef, type ReactNode } from 'react'

export type TwinApproach = { label: 'N' | 'S' | 'E' | 'W'; vph: number; ratio: number; queueVeh?: number; tag?: string }
export type TwinPlan = { cycle: number; green: [number, number] }
export type TwinIncident = { approach: number; kind: 'accident' | 'blockage' | 'capacity' } | null
export type PhaseState = { phase: 0 | 1; state: 'green' | 'amber' | 'red'; remaining: number; tc: number; cycle: number; stopped: number[]; served: number }

type Props = {
  approaches: TwinApproach[]       // order N, S, E, W
  plan: TwinPlan
  leftHand?: boolean
  speed?: number
  height?: number
  incident?: TwinIncident
  seed?: number
  india?: boolean                  // vehicle mix: taxis, auto-rickshaws, buses
  showLabels?: boolean
  onPhase?: (s: PhaseState) => void
  children?: ReactNode
  className?: string
}

// ---------------------------------------------------------------- geometry (metres)
const RW = 14, SW = 5, EXT = 190, ZEB0 = RW + 1.2, ZEB1 = RW + 5.2
const S_STOP = EXT - (RW + 6.5)
const DIRS: Record<string, [number, number]> = { N: [0, 1], S: [0, -1], E: [-1, 0], W: [1, 0] }
const AMBER = 3, ALLRED = 2
const C30 = Math.cos(Math.PI / 6), S30 = 0.5

function mulberry(seed: number) {
  let a = seed >>> 0
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
}
export const ratioColor = (r: number) => (r < 0.55 ? '#34d399' : r < 0.8 ? '#a3e635' : r < 0.95 ? '#fbbf24' : r < 1.05 ? '#fb923c' : '#f87171')

type Veh = { id: number; a: number; lane: number; s: number; v: number; len: number; wid: number; h: number; kind: string; color: string; roof: string; vmax: number }
type Ped = { arm: number; u: number; dir: 1 | -1; v: number; color: string; off: number }
type Sprite = { c: HTMLCanvasElement; x: number; y: number; depth: number }

export default function IsoTwin({ approaches, plan, leftHand = false, speed = 1, height = 560, incident = null, seed = 7, india = false, showLabels = true, onPhase, children, className }: Props) {
  const wrap = useRef<HTMLDivElement>(null)
  const cvs = useRef<HTMLCanvasElement>(null)
  const props = useRef({ approaches, plan, leftHand, speed, incident, india, showLabels, onPhase })
  props.current = { approaches, plan, leftHand, speed, incident, india, showLabels, onPhase }

  useEffect(() => {
    const canvas = cvs.current!, box = wrap.current!
    const ctx = canvas.getContext('2d')!
    let W = 0, H = 0, k = 5, ox = 0, oy = 0, dpr = 1
    let base: HTMLCanvasElement | null = null
    let sprites: Sprite[] = []
    let layoutKey = ''
    const rnd = mulberry(seed), prnd = mulberry(seed * 31 + 5)
    const veh: Veh[][] = [[], [], [], []]
    const pending = [0, 0, 0, 0]
    const nextArr = [0, 0, 0, 0].map(() => rnd() * 3)
    let peds: Ped[] = []
    let simT = 0, tc = 0, vid = 0, served = 0, lastReport = 0, raf = 0, last = performance.now(), acc = 0

    const P = (x: number, y: number, z = 0): [number, number] => [ox + (x - y) * C30 * k, oy + (x + y) * S30 * k - z * k]
    const side = (a: number): [number, number] => { const [dx, dy] = DIRS['NSEW'[a]]; return props.current.leftHand ? [dy, -dx] : [-dy, dx] }
    const pos = (a: number, s: number, off: number): [number, number] => {
      const [dx, dy] = DIRS['NSEW'[a]], [sx, sy] = side(a)
      return [-dx * EXT + dx * s + sx * off, -dy * EXT + dy * s + sy * off]
    }
    const laneOff = (lane: number) => (lane === 0 ? 1.9 : 5.4)

    // ---------------------------------------------------------- static layers
    function poly(c: CanvasRenderingContext2D, pts: [number, number][], fill?: string | CanvasGradient, stroke?: string, lw = 1) {
      c.beginPath(); pts.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y))); c.closePath()
      if (fill) { c.fillStyle = fill; c.fill() }
      if (stroke) { c.strokeStyle = stroke; c.lineWidth = lw; c.stroke() }
    }
    const quad = (x0: number, y0: number, x1: number, y1: number, z = 0) => [P(x0, y0, z), P(x1, y0, z), P(x1, y1, z), P(x0, y1, z)] as [number, number][]

    function drawBase() {
      base = document.createElement('canvas'); base.width = W * dpr; base.height = H * dpr
      const c = base.getContext('2d')!; c.scale(dpr, dpr)
      const g = c.createRadialGradient(W / 2, H * 0.5, 10, W / 2, H * 0.5, Math.max(W, H) * 0.8)
      g.addColorStop(0, '#0d1834'); g.addColorStop(1, '#050a18'); c.fillStyle = g; c.fillRect(0, 0, W, H)
      const R = 260
      // city blocks (pavement plates) in four quadrants
      for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
        const x0 = sx < 0 ? -R : RW, x1 = sx < 0 ? -RW : R, y0 = sy < 0 ? -R : RW, y1 = sy < 0 ? -RW : R
        poly(c, quad(x0, y0, x1, y1), '#141f3d')
        poly(c, quad(sx < 0 ? x0 : x0 + SW, sy < 0 ? y0 : y0 + SW, sx < 0 ? x1 - SW : x1, sy < 0 ? y1 - SW : y1), '#0f1830')
      }
      // plaza in the front quadrant
      poly(c, quad(RW + SW + 2, RW + SW + 2, RW + 46, RW + 46), '#13254a', '#1e3a8a55', 1)
      c.save(); c.globalAlpha = 0.5
      for (let r = 6; r < 18; r += 4) { const [cx, cy] = P(RW + 26, RW + 26); c.beginPath(); c.ellipse(cx, cy, r * k * C30 * 1.15, r * k * S30 * 1.15, 0, 0, Math.PI * 2); c.strokeStyle = '#38bdf833'; c.stroke() }
      c.restore()
      // holographic grid
      c.save(); c.strokeStyle = '#38bdf80d'; c.lineWidth = 1
      for (let v = -R; v <= R; v += 20) { c.beginPath(); c.moveTo(...P(v, -R)); c.lineTo(...P(v, R)); c.stroke(); c.beginPath(); c.moveTo(...P(-R, v)); c.lineTo(...P(R, v)); c.stroke() }
      c.restore()
      // roads
      const asphalt = '#0b1224'
      poly(c, quad(-R, -RW, R, RW), asphalt); poly(c, quad(-RW, -R, RW, R), asphalt)
      // kerbs
      c.save(); c.strokeStyle = '#2b3b66'; c.lineWidth = 1.2
      for (const s of [-1, 1]) {
        for (const [a0, a1] of [[-R, -RW], [RW, R]]) {
          c.beginPath(); c.moveTo(...P(a0, s * RW)); c.lineTo(...P(a1, s * RW)); c.stroke()
          c.beginPath(); c.moveTo(...P(s * RW, a0)); c.lineTo(...P(s * RW, a1)); c.stroke()
        }
      }
      c.restore()
      // lane markings
      const dash = (x0: number, y0: number, x1: number, y1: number, col: string, w: number, d: number[]) => { c.save(); c.setLineDash(d.map((v) => v * k)); c.strokeStyle = col; c.lineWidth = w; c.beginPath(); c.moveTo(...P(x0, y0)); c.lineTo(...P(x1, y1)); c.stroke(); c.restore() }
      for (const [a0, a1] of [[-R, -(RW + 6)], [RW + 6, R]]) {
        dash(a0, -0.25, a1, -0.25, '#facc15aa', 1.2, []); dash(a0, 0.25, a1, 0.25, '#facc15aa', 1.2, [])
        dash(-0.25, a0, -0.25, a1, '#facc15aa', 1.2, []); dash(0.25, a0, 0.25, a1, '#facc15aa', 1.2, [])
        for (const o of [-3.6, 3.6, -7.2, 7.2]) { dash(a0, o, a1, o, '#cbd5e155', 1, [3, 5]); dash(o, a0, o, a1, '#cbd5e155', 1, [3, 5]) }
      }
      // zebra crossings
      c.fillStyle = '#e2e8f0b8'
      for (let u = -RW + 0.6; u < RW - 0.4; u += 1.6) {
        poly(c, quad(u, -ZEB1, u + 0.8, -ZEB0), '#e2e8f0a8'); poly(c, quad(u, ZEB0, u + 0.8, ZEB1), '#e2e8f0a8')
        poly(c, quad(-ZEB1, u, -ZEB0, u + 0.8), '#e2e8f0a8'); poly(c, quad(ZEB0, u, ZEB1, u + 0.8), '#e2e8f0a8')
      }
      // junction box hatch
      c.save(); c.globalAlpha = 0.25; poly(c, quad(-RW, -RW, RW, RW), undefined, '#facc15', 1); c.restore()
      // street-lamp light pools
      c.save(); c.globalCompositeOperation = 'lighter'
      for (const [x, y] of lampSpots()) { const [px, py] = P(x, y); const gr = c.createRadialGradient(px, py, 0, px, py, 16 * k); gr.addColorStop(0, '#fde68a30'); gr.addColorStop(1, '#fde68a00'); c.fillStyle = gr; c.beginPath(); c.ellipse(px, py, 16 * k, 9 * k, 0, 0, Math.PI * 2); c.fill() }
      c.restore()
      // vignette
      const vg = c.createRadialGradient(W / 2, H / 2, Math.min(W, H) * 0.35, W / 2, H / 2, Math.max(W, H) * 0.75)
      vg.addColorStop(0, '#00000000'); vg.addColorStop(1, '#020617cc'); c.fillStyle = vg; c.fillRect(0, 0, W, H)
    }
    const lampSpots = () => { const out: [number, number][] = []; for (const d of [35, 75, 115]) for (const s of [-1, 1]) { out.push([d * s, -(RW + 2)], [d * s, RW + 2], [-(RW + 2), d * s], [RW + 2, d * s]) } return out }

    function boxSprite(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, o: { top: string; left: string; right: string; win?: { lit: number; color: string }; rim?: string; beacon?: boolean; rng?: () => number }): Sprite {
      const pts = [P(x0, y0, z0), P(x1, y0, z0), P(x1, y1, z0), P(x0, y1, z0), P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)]
      const minx = Math.floor(Math.min(...pts.map((p) => p[0]))) - 3, maxx = Math.ceil(Math.max(...pts.map((p) => p[0]))) + 3
      const miny = Math.floor(Math.min(...pts.map((p) => p[1]))) - 6, maxy = Math.ceil(Math.max(...pts.map((p) => p[1]))) + 3
      const c = document.createElement('canvas'); c.width = Math.max(1, (maxx - minx) * dpr); c.height = Math.max(1, (maxy - miny) * dpr)
      const g = c.getContext('2d')!; g.scale(dpr, dpr); g.translate(-minx, -miny)
      const Q = (a: [number, number, number][]) => a.map(([x, y, z]) => P(x, y, z))
      const fr = Q([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]])
      const fl = Q([[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]])
      const gr1 = g.createLinearGradient(0, fr[2][1], 0, fr[1][1]); gr1.addColorStop(0, o.right); gr1.addColorStop(1, '#070c1c')
      const gr2 = g.createLinearGradient(0, fl[2][1], 0, fl[1][1]); gr2.addColorStop(0, o.left); gr2.addColorStop(1, '#070c1c')
      poly(g, fr, gr1); poly(g, fl, gr2)
      if (o.win && o.rng) {
        const rng = o.rng, floor = 3.4
        for (let z = z0 + 2.2; z < z1 - 1.5; z += floor) {
          for (let u = y0 + 1.2; u < y1 - 1.4; u += 2.6) if (rng() < o.win.lit) poly(g, Q([[x1 + 0.02, u, z], [x1 + 0.02, u + 1.4, z], [x1 + 0.02, u + 1.4, z + 1.6], [x1 + 0.02, u, z + 1.6]]), rng() < 0.75 ? o.win.color : '#7dd3fc')
          for (let u = x0 + 1.2; u < x1 - 1.4; u += 2.6) if (rng() < o.win.lit) poly(g, Q([[u, y1 + 0.02, z], [u + 1.4, y1 + 0.02, z], [u + 1.4, y1 + 0.02, z + 1.6], [u, y1 + 0.02, z + 1.6]]), rng() < 0.75 ? o.win.color : '#7dd3fc')
        }
      }
      poly(g, Q([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]), o.top, o.rim ?? '#38bdf855', 1)
      if (o.rim) { g.save(); g.strokeStyle = o.rim; g.lineWidth = 1.4; g.shadowColor = o.rim; g.shadowBlur = 8; g.beginPath(); g.moveTo(...P(x0, y1, z1)); g.lineTo(...P(x1, y1, z1)); g.lineTo(...P(x1, y0, z1)); g.stroke(); g.restore() }
      if (o.beacon) { const [bx, by] = P((x0 + x1) / 2, (y0 + y1) / 2, z1 + 1.5); g.fillStyle = '#f87171'; g.shadowColor = '#f87171'; g.shadowBlur = 10; g.beginPath(); g.arc(bx, by, 2, 0, Math.PI * 2); g.fill() }
      return { c, x: minx, y: miny, depth: (x0 + x1) / 2 + (y0 + y1) / 2 }
    }

    function treeSprite(x: number, y: number, r: number, rng: () => number): Sprite {
      const [px, py] = P(x, y), rr = r * k, h = (3 + rng() * 2) * k
      const c = document.createElement('canvas'); const w = Math.ceil(rr * 2.6 + 6), hh = Math.ceil(rr * 2 + h + 8)
      c.width = w * dpr; c.height = hh * dpr
      const g = c.getContext('2d')!; g.scale(dpr, dpr)
      const cx = w / 2, base = hh - 4
      g.fillStyle = '#00000066'; g.beginPath(); g.ellipse(cx + rr * 0.3, base, rr * 1.1, rr * 0.55, 0, 0, Math.PI * 2); g.fill()
      g.strokeStyle = '#3f2d1d'; g.lineWidth = Math.max(1, k * 0.35); g.beginPath(); g.moveTo(cx, base); g.lineTo(cx, base - h); g.stroke()
      const gr = g.createRadialGradient(cx - rr * 0.3, base - h - rr * 0.4, rr * 0.1, cx, base - h, rr * 1.1)
      const hue = rng() < 0.5 ? ['#1f7a54', '#0b3a2a'] : ['#2b8a5e', '#0d3326']
      gr.addColorStop(0, hue[0]); gr.addColorStop(1, hue[1]); g.fillStyle = gr
      g.beginPath(); g.arc(cx, base - h, rr, 0, Math.PI * 2); g.fill()
      return { c, x: px - cx, y: py - base, depth: x + y }
    }

    function lampSprite(x: number, y: number): Sprite {
      const [px, py] = P(x, y), h = 7 * k
      const c = document.createElement('canvas'); const w = 24, hh = Math.ceil(h + 16)
      c.width = w * dpr; c.height = hh * dpr
      const g = c.getContext('2d')!; g.scale(dpr, dpr)
      g.strokeStyle = '#64748b'; g.lineWidth = 1.2; g.beginPath(); g.moveTo(12, hh - 2); g.lineTo(12, hh - 2 - h); g.stroke()
      const gr = g.createRadialGradient(12, hh - 2 - h, 0, 12, hh - 2 - h, 9); gr.addColorStop(0, '#fff7d6'); gr.addColorStop(0.3, '#fde68aaa'); gr.addColorStop(1, '#fde68a00')
      g.fillStyle = gr; g.beginPath(); g.arc(12, hh - 2 - h, 9, 0, Math.PI * 2); g.fill()
      return { c, x: px - 12, y: py - (hh - 2), depth: x + y }
    }

    function buildScene() {
      const rng = mulberry(seed * 7 + 3)
      sprites = []
      const quadrants: [number, number, number, number][] = [[-1, -1, 34, 92], [1, -1, 16, 44], [-1, 1, 16, 44], [1, 1, 6, 14]]
      for (const [sx, sy, hmin, hmax] of quadrants) {
        for (let gx = 0; gx < 5; gx++) for (let gy = 0; gy < 5; gy++) {
          const ax = RW + SW + 3 + gx * 27, ay = RW + SW + 3 + gy * 27
          if (sx > 0 && sy > 0 && ax < 70 && ay < 70) continue                     // plaza and open corner in front
          if (rng() < 0.12) continue
          const w = 17 + rng() * 7, d = 17 + rng() * 7
          const x0 = sx > 0 ? ax : -ax - w, y0 = sy > 0 ? ay : -ay - d
          const far = (gx + gy) / 8
          const front = (sx < 0 && sy > 0 && gy === 0) || (sx > 0 && sy < 0 && gx === 0)       // lots that would hide an approach road
          const hgt = front ? 7 + rng() * 7 : hmin + (hmax - hmin) * (0.35 + 0.65 * rng()) * (sx < 0 && sy < 0 ? 0.7 + far * 0.6 : 1)
          const tone = ['#1b2a52', '#18244a', '#1f2f5e', '#16213f'][Math.floor(rng() * 4)]
          sprites.push(boxSprite(x0, y0, 0, x0 + w, y0 + d, hgt, { top: tone, left: '#22325f', right: '#17234a', win: { lit: 0.35 + rng() * 0.3, color: rng() < 0.5 ? '#fcd34dcc' : '#fde68aaa' }, rim: rng() < 0.35 ? '#22d3ee' : undefined, beacon: hgt > 60, rng }))
        }
      }
      // kiosks in the plaza
      sprites.push(boxSprite(RW + 30, RW + 9, 0, RW + 38, RW + 14, 3.2, { top: '#0e7490', left: '#155e75', right: '#164e63', rim: '#22d3ee' }))
      // trees along sidewalks and in the plaza
      for (const d of [28, 48, 68, 92, 118, 142]) for (const s of [-1, 1]) {
        for (const [x, y] of [[d * s, -(RW + 3.2)], [d * s, RW + 3.2], [-(RW + 3.2), d * s], [RW + 3.2, d * s]] as [number, number][]) if (rng() < 0.8) sprites.push(treeSprite(x, y, 2.2 + rng() * 1.2, rng))
      }
      for (let i = 0; i < 9; i++) sprites.push(treeSprite(RW + 12 + rng() * 32, RW + 12 + rng() * 32, 2.5 + rng() * 1.5, rng))
      for (const [x, y] of lampSpots()) sprites.push(lampSprite(x, y))
    }

    function layout() {
      const r = box.getBoundingClientRect()
      W = Math.max(320, Math.round(r.width)); H = height
      dpr = Math.min(window.devicePixelRatio || 1, 2)
      canvas.width = W * dpr; canvas.height = H * dpr; canvas.style.width = `${W}px`; canvas.style.height = `${H}px`
      k = Math.max(2.3, Math.min(7.5, W / 205, H / 88)); ox = W / 2; oy = H * 0.5
      const key = `${W}x${H}x${dpr}`
      if (key !== layoutKey) { layoutKey = key; drawBase(); buildScene() }
    }

    // ---------------------------------------------------------- simulation
    function signalState(a: number) {
      const { cycle, green } = props.current.plan
      const C = Math.max(30, cycle), gA = Math.max(5, green[0]), gB = Math.max(5, green[1])
      const t = tc % C
      const ph = a < 2 ? 0 : 1
      const segs = [gA, AMBER, ALLRED, gB, AMBER, ALLRED]
      let acc0 = 0, seg = 0
      for (; seg < 6; seg++) { if (t < acc0 + segs[seg]) break; acc0 += segs[seg] }
      const rem = acc0 + segs[Math.min(seg, 5)] - t
      const active = seg < 3 ? 0 : 1, sub = seg % 3
      const st: 'green' | 'amber' | 'red' = active !== ph ? 'red' : sub === 0 ? 'green' : sub === 1 ? 'amber' : 'red'
      return { st, active, sub, rem, C }
    }
    function blockAt(a: number, lane: number) {
      const inc = props.current.incident
      if (!inc || inc.approach !== a) return null
      if (inc.kind === 'blockage') return S_STOP - 34
      if (inc.kind === 'accident' && lane === 1) return S_STOP - 34
      return null
    }
    const pick = (r: number) => {
      const india = props.current.india
      if (india) {
        if (r < 0.08) return { kind: 'bus', len: 11, wid: 2.5, h: 3.1, vmax: 10, color: '#b91c1c', roof: '#ef4444' }
        if (r < 0.28) return { kind: 'auto', len: 2.8, wid: 1.4, h: 1.7, vmax: 9, color: '#15803d', roof: '#facc15' }
        if (r < 0.45) return { kind: 'taxi', len: 4.1, wid: 1.7, h: 1.45, vmax: 12, color: '#111827', roof: '#facc15' }
        if (r < 0.52) return { kind: 'truck', len: 7.5, wid: 2.4, h: 2.9, vmax: 10, color: '#334155', roof: '#64748b' }
      } else {
        if (r < 0.05) return { kind: 'bus', len: 11, wid: 2.5, h: 3.1, vmax: 11, color: '#e2e8f0', roof: '#cbd5e1' }
        if (r < 0.13) return { kind: 'truck', len: 8, wid: 2.4, h: 3, vmax: 11, color: '#475569', roof: '#94a3b8' }
      }
      const cols = ['#e5e7eb', '#9ca3af', '#1f2937', '#dc2626', '#2563eb', '#0ea5e9', '#f8fafc', '#7c3aed', '#0f766e']
      const col = cols[Math.floor(r * 997) % cols.length]
      return { kind: 'car', len: 4.4, wid: 1.8, h: 1.45, vmax: 13.5, color: col, roof: col }
    }
    function step(dt: number) {
      simT += dt; tc += dt
      const A = props.current.approaches
      for (let a = 0; a < 4; a++) {
        const lam = Math.min(0.75, Math.max(0, (A[a]?.vph ?? 0) / 3600))
        nextArr[a] -= dt
        while (nextArr[a] <= 0) { pending[a]++; nextArr[a] += lam > 0 ? -Math.log(1 - rnd() * 0.999) / lam : 9999 }
        if (pending[a] > 0) {
          const r = rnd(), lane = rnd() < 0.5 ? 0 : 1, t = pick(r)
          const L = veh[a].filter((v) => v.lane === lane)
          const last2 = L.length ? Math.min(...L.map((v) => v.s - v.len / 2)) : 1e9
          const blocked = blockAt(a, lane)
          if (last2 > t.len + 3 && !(blocked !== null && blocked < 12)) { veh[a].push({ id: vid++, a, lane, s: 0, v: t.vmax * 0.8, ...t }); pending[a]-- }
          else { pending[a] = Math.min(pending[a], 40) }
        }
        const sig = signalState(a)
        for (const lane of [0, 1]) {
          const L = veh[a].filter((v) => v.lane === lane).sort((p, q) => q.s - p.s)
          const blk = blockAt(a, lane)
          for (let i = 0; i < L.length; i++) {
            const v = L[i]
            let gap = 1e9
            if (i > 0) gap = L[i - 1].s - L[i - 1].len / 2 - (v.s + v.len / 2)
            const front = v.s + v.len / 2
            if (front <= S_STOP + 0.3) {
              const dStop = S_STOP - front
              const mustStop = sig.st === 'red' || (sig.st === 'amber' && dStop > (v.v * v.v) / 6 + 1)
              if (mustStop) gap = Math.min(gap, dStop + 1.2)
            }
            if (blk !== null && front <= blk + 0.5) gap = Math.min(gap, blk - front + 1)
            const vt = Math.min(v.vmax * (props.current.incident?.kind === 'capacity' ? 0.6 : 1), Math.sqrt(Math.max(0, 2 * 4 * (gap - 2.2))))
            v.v = vt > v.v ? Math.min(vt, v.v + 2.6 * dt) : Math.max(vt, v.v - 8 * dt)
            v.s += v.v * dt
          }
        }
        const before = veh[a].length
        veh[a] = veh[a].filter((v) => v.s < 2 * EXT + 20)
        served += before - veh[a].length
      }
      // pedestrians: arm crossings open while the crossed road is stopped
      for (let arm = 0; arm < 4; arm++) {
        const crossedPhase = arm < 2 ? 0 : 1
        const st = signalState(arm)
        const walk = st.active !== crossedPhase && st.sub === 0 && st.rem > 4
        if (walk && prnd() < dt * 0.35) {
          const dir: 1 | -1 = prnd() < 0.5 ? 1 : -1
          peds.push({ arm, u: dir === 1 ? -RW - 1.5 : RW + 1.5, dir, v: 1.1 + prnd() * 0.5, color: ['#f472b6', '#fbbf24', '#60a5fa', '#e2e8f0', '#34d399', '#f87171'][Math.floor(prnd() * 6)], off: (prnd() - 0.5) * 2.6 })
        }
      }
      for (const p of peds) p.u += p.dir * p.v * dt
      peds = peds.filter((p) => (p.dir === 1 ? p.u < RW + 1.6 : p.u > -RW - 1.6))
    }

    // ---------------------------------------------------------- drawing
    function drawVehicle(v: Veh) {
      const [dx, dy] = DIRS['NSEW'[v.a]]
      const [cx, cy] = pos(v.a, v.s, laneOff(v.lane))
      const hl = v.len / 2, hw = v.wid / 2
      const x0 = cx - (dx ? hl : hw), x1 = cx + (dx ? hl : hw), y0 = cy - (dy ? hl : hw), y1 = cy + (dy ? hl : hw)
      // shadow
      ctx.fillStyle = '#00000070'; ctx.beginPath(); quad(x0 + 0.4, y0 + 0.4, x1 + 0.6, y1 + 0.6).forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.fill()
      const body = v.kind === 'bus' || v.kind === 'truck' ? v.h : v.h * 0.6
      faceBox(x0, y0, 0.25, x1, y1, body, v.color)
      if (v.kind === 'car' || v.kind === 'taxi') {
        const ix = dx ? v.len * 0.22 : 0.2, iy = dy ? v.len * 0.22 : 0.2
        faceBox(x0 + ix + (dx < 0 ? -0.3 : dx > 0 ? -0.3 : 0), y0 + iy, body, x1 - ix, y1 - iy, v.h, v.kind === 'taxi' ? '#facc15' : shade(v.color, 0.75), '#0f172a')
      } else if (v.kind === 'auto') {
        faceBox(x0 + 0.15, y0 + 0.15, body, x1 - 0.15, y1 - 0.15, v.h, '#facc15')
      } else if (v.kind === 'bus') {
        // window band
        ctx.fillStyle = '#93c5fd55'; const pts = dx ? [P(x0 + 0.5, y1, body * 0.62), P(x1 - 0.5, y1, body * 0.62), P(x1 - 0.5, y1, body * 0.86), P(x0 + 0.5, y1, body * 0.86)] : [P(x1, y0 + 0.5, body * 0.62), P(x1, y1 - 0.5, body * 0.62), P(x1, y1 - 0.5, body * 0.86), P(x1, y0 + 0.5, body * 0.86)]
        ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.fill()
      }
      // lights on the visible end
      const frontVisible = dx > 0 || dy > 0
      const endX = dx ? (dx > 0 ? x1 : x1) : null, endY = dy ? (dy > 0 ? y1 : y1) : null
      ctx.save(); ctx.shadowBlur = 8
      const col = frontVisible ? '#fffbe6' : '#ff3b3b'; ctx.shadowColor = col; ctx.fillStyle = col
      for (const o of [-hw * 0.65, hw * 0.65]) {
        const [lx, ly] = endX != null ? P(endX + 0.05, cy + o, 0.7) : P(cx + o, (endY as number) + 0.05, 0.7)
        ctx.beginPath(); ctx.arc(lx, ly, Math.max(1, k * 0.22), 0, Math.PI * 2); ctx.fill()
      }
      ctx.restore()
      if (frontVisible) {
        const [hx, hy] = P(cx + dx * (hl + 5), cy + dy * (hl + 5))
        ctx.save(); ctx.globalCompositeOperation = 'lighter'
        const gr = ctx.createRadialGradient(hx, hy, 0, hx, hy, 5 * k); gr.addColorStop(0, '#fff7cc26'); gr.addColorStop(1, '#fff7cc00')
        ctx.fillStyle = gr; ctx.beginPath(); ctx.ellipse(hx, hy, 5 * k, 3 * k, 0, 0, Math.PI * 2); ctx.fill(); ctx.restore()
      }
    }
    function shade(hex: string, f: number) {
      const n = parseInt(hex.slice(1), 16), r = Math.round(((n >> 16) & 255) * f), g = Math.round(((n >> 8) & 255) * f), b = Math.round((n & 255) * f)
      return `rgb(${r},${g},${b})`
    }
    function faceBox(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, col: string, glass?: string) {
      const f = (pts: [number, number][], c: string) => { ctx.fillStyle = c; ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath(); ctx.fill() }
      f([P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z1), P(x1, y0, z1)], glass ?? shade(col.startsWith('#') ? col : '#888888', 0.55))
      f([P(x0, y1, z0), P(x1, y1, z0), P(x1, y1, z1), P(x0, y1, z1)], glass ?? shade(col.startsWith('#') ? col : '#888888', 0.75))
      f([P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)], col)
    }
    function drawPed(p: Ped) {
      const at = p.arm, d = at === 0 ? -(ZEB0 + ZEB1) / 2 : at === 1 ? (ZEB0 + ZEB1) / 2 : at === 2 ? (ZEB0 + ZEB1) / 2 : -(ZEB0 + ZEB1) / 2
      const [x, y] = at < 2 ? [p.u, d + p.off * 0.5] : [d + p.off * 0.5, p.u]
      const [px, py] = P(x, y, 0), [hx, hy] = P(x, y, 1.7)
      ctx.strokeStyle = p.color; ctx.lineWidth = Math.max(1.5, k * 0.45); ctx.lineCap = 'round'
      ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(hx, hy + k * 0.35); ctx.stroke()
      ctx.fillStyle = '#fcd9b6'; ctx.beginPath(); ctx.arc(hx, hy, Math.max(1.4, k * 0.3), 0, Math.PI * 2); ctx.fill()
    }
    function drawSignal(a: number) {
      const sg = signalState(a)
      const [sx, sy] = side(a), [dx, dy] = DIRS['NSEW'[a]]
      const s = S_STOP + 1.5
      const x = -dx * EXT + dx * s + sx * (RW + 2.2), y = -dy * EXT + dy * s + sy * (RW + 2.2)
      const [bx, by] = P(x, y), [tx, ty] = P(x, y, 6.2)
      ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(tx, ty); ctx.stroke()
      const hw = Math.max(6, k * 1.45), hh = hw * 2.6
      ctx.fillStyle = '#0f172a'; ctx.strokeStyle = '#334155'; ctx.lineWidth = 1
      ctx.beginPath(); ctx.roundRect(tx - hw / 2, ty - hh, hw, hh, 2); ctx.fill(); ctx.stroke()
      const cols = [['red', '#ef4444'], ['amber', '#f59e0b'], ['green', '#22c55e']] as const
      cols.forEach(([n, c], i) => {
        const on = sg.st === n
        ctx.save(); if (on) { ctx.shadowColor = c; ctx.shadowBlur = 12 }
        ctx.fillStyle = on ? c : '#1e293b'; ctx.beginPath(); ctx.arc(tx, ty - hh + hw * 0.45 + i * hw * 0.85, hw * 0.3, 0, Math.PI * 2); ctx.fill(); ctx.restore()
      })
    }
    function drawStopBar(a: number) {
      const sg = signalState(a)
      const c = sg.st === 'green' ? '#22c55e' : sg.st === 'amber' ? '#f59e0b' : '#ef4444'
      const p0 = pos(a, S_STOP, 0.6), p1 = pos(a, S_STOP, 7)
      ctx.save(); ctx.strokeStyle = c; ctx.lineWidth = Math.max(2, k * 0.55); ctx.shadowColor = c; ctx.shadowBlur = 14
      ctx.beginPath(); ctx.moveTo(...P(...p0)); ctx.lineTo(...P(...p1)); ctx.stroke(); ctx.restore()
    }
    function drawFlow(a: number, t: number) {
      const ap = props.current.approaches[a]; if (!ap) return
      const col = ratioColor(ap.ratio)
      const pts: [number, number][] = []
      for (let s = EXT - 105; s <= EXT + 48; s += 3) pts.push(P(...pos(a, s, 3.6)))
      ctx.save(); ctx.globalCompositeOperation = 'lighter'
      ctx.strokeStyle = col + '30'; ctx.lineWidth = 6.2 * k; ctx.lineCap = 'round'
      ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke()
      ctx.strokeStyle = col + 'aa'; ctx.lineWidth = Math.max(1.5, k * 0.35); ctx.setLineDash([2.5 * k, 3 * k]); ctx.lineDashOffset = -t * 9 * k * Math.min(1.6, 0.4 + ap.vph / 1200)
      ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke()
      // arrow head
      const [hx, hy] = P(...pos(a, EXT + 52, 3.6)), [bx, by] = P(...pos(a, EXT + 44, 3.6))
      const ang = Math.atan2(hy - by, hx - bx)
      ctx.setLineDash([]); ctx.fillStyle = col + 'cc'; ctx.beginPath(); ctx.moveTo(hx, hy); ctx.lineTo(hx - Math.cos(ang - 0.5) * 2.6 * k, hy - Math.sin(ang - 0.5) * 2.6 * k); ctx.lineTo(hx - Math.cos(ang + 0.5) * 2.6 * k, hy - Math.sin(ang + 0.5) * 2.6 * k); ctx.fill()
      ctx.restore()
    }
    function drawIncident(t: number) {
      const inc = props.current.incident; if (!inc) return
      if (inc.kind === 'capacity') return
      const s = S_STOP - 34
      const flash = Math.sin(t * 8) > 0
      const lanes = inc.kind === 'blockage' ? [0, 1] : [1]
      for (const lane of lanes) {
        const [x, y] = pos(inc.approach, s + 1, laneOff(lane))
        const [dx, dy] = DIRS['NSEW'[inc.approach]]
        if (inc.kind === 'accident') {
          if (dx) { faceBox(x - 2.2, y - 0.9, 0.25, x + 2.2, y + 0.9, 1.1, '#e5e7eb'); faceBox(x + 2.6, y - 2.0, 0.25, x + 4.4, y + 2.2, 1.1, '#dc2626') }
          else { faceBox(x - 0.9, y - 2.2, 0.25, x + 0.9, y + 2.2, 1.1, '#e5e7eb'); faceBox(x - 2.0, y + 2.6, 0.25, x + 2.2, y + 4.4, 1.1, '#dc2626') }
        } else {
          ;[-1.6, 0, 1.6].forEach((o, i) => { const bx = x + (dx ? 0 : o), by = y + (dy ? 0 : o); faceBox(bx - 0.45, by - 0.45, 0, bx + 0.45, by + 0.45, 1.1, i % 2 ? '#ef4444' : '#f8fafc') })
        }
        for (const c of [-3.5, -5.5]) { const [cx, cy] = pos(inc.approach, s + c, laneOff(lane)); const [px, py] = P(cx, cy, 0), [tx, ty] = P(cx, cy, 0.9); ctx.fillStyle = '#f97316'; ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(px - k * 0.5, py); ctx.lineTo(px + k * 0.5, py); ctx.fill() }
        const [gx, gy] = P(x, y, 2)
        if (flash) { ctx.save(); ctx.globalCompositeOperation = 'lighter'; const gr = ctx.createRadialGradient(gx, gy, 0, gx, gy, 9 * k); gr.addColorStop(0, inc.kind === 'accident' ? '#fb923c88' : '#ef444488'); gr.addColorStop(1, '#00000000'); ctx.fillStyle = gr; ctx.beginPath(); ctx.arc(gx, gy, 9 * k, 0, Math.PI * 2); ctx.fill(); ctx.restore() }
      }
    }
    function chip(x: number, y: number, lines: [string, string?][], col: string) {
      ctx.save(); ctx.font = '600 11px Inter, system-ui, sans-serif'
      const w = Math.max(...lines.map(([t]) => ctx.measureText(t).width)) + 22, h = 8 + lines.length * 15
      x = Math.min(Math.max(x, w / 2 + 6), W - w / 2 - 6); y = Math.min(Math.max(y, h + 6), H - 8)
      if (x - w / 2 < 330 && y - h < 84) y = 84 + h                                // keep clear of the top-left HUD
      ctx.fillStyle = '#060c1fdd'; ctx.strokeStyle = col + '99'; ctx.lineWidth = 1
      ctx.beginPath(); ctx.roundRect(x - w / 2, y - h, w, h, 7); ctx.fill(); ctx.stroke()
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x - w / 2 + 9, y - h + 11.5, 3, 0, Math.PI * 2); ctx.fill()
      lines.forEach(([t, c], i) => { ctx.fillStyle = c ?? '#e2e8f0'; ctx.font = i ? '500 10.5px Inter, system-ui, sans-serif' : '600 11px Inter, system-ui, sans-serif'; ctx.fillText(t, x - w / 2 + 16, y - h + 15.5 + i * 15) })
      ctx.beginPath(); ctx.moveTo(x - 4, y); ctx.lineTo(x, y + 5); ctx.lineTo(x + 4, y); ctx.fillStyle = '#060c1fdd'; ctx.fill()
      ctx.restore()
    }

    function frame(now: number) {
      raf = requestAnimationFrame(frame)
      if (!W) layout()
      const dtReal = Math.min(0.1, (now - last) / 1000); last = now
      const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
      acc += dtReal * Math.max(0, props.current.speed) * (reduce ? 0.25 : 1)
      let n = 0
      while (acc > 1 / 30 && n < 20) { step(1 / 30); acc -= 1 / 30; n++ }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      if (base) ctx.drawImage(base, 0, 0, W, H)
      for (let a = 0; a < 4; a++) drawFlow(a, simT)
      for (let a = 0; a < 4; a++) drawStopBar(a)
      // depth-sorted drawables
      type D = { d: number; f: () => void }
      const ds: D[] = sprites.map((s) => ({ d: s.depth, f: () => ctx.drawImage(s.c, s.x, s.y, s.c.width / dpr, s.c.height / dpr) }))
      for (let a = 0; a < 4; a++) for (const v of veh[a]) { const [x, y] = pos(a, v.s, laneOff(v.lane)); ds.push({ d: x + y, f: () => drawVehicle(v) }) }
      for (const p of peds) { const d = p.arm < 2 ? (p.arm === 0 ? -ZEB0 : ZEB0) + p.u : (p.arm === 2 ? ZEB0 : -ZEB0) + p.u; ds.push({ d, f: () => drawPed(p) }) }
      for (let a = 0; a < 4; a++) { const [sx, sy] = side(a), [dx, dy] = DIRS['NSEW'[a]]; const s = S_STOP + 1.5; const x = -dx * EXT + dx * s + sx * (RW + 2.2), y = -dy * EXT + dy * s + sy * (RW + 2.2); ds.push({ d: x + y + 0.5, f: () => drawSignal(a) }) }
      ds.push({ d: -1e9, f: () => drawIncident(simT) })
      ds.sort((p, q) => p.d - q.d)
      for (const o of ds) o.f()
      // waiting pedestrians on corners
      ctx.fillStyle = '#cbd5e1aa'
      for (const [cx, cy] of [[-RW - 2, -RW - 2], [RW + 2, -RW - 2], [-RW - 2, RW + 2], [RW + 2, RW + 2]]) for (let i = 0; i < 2; i++) { const [px, py] = P(cx + i * 0.8, cy - i * 0.6, 1.2); ctx.beginPath(); ctx.arc(px, py, Math.max(1.2, k * 0.25), 0, Math.PI * 2); ctx.fill() }
      if (props.current.showLabels) {
        const A = props.current.approaches
        for (let a = 0; a < 4; a++) {
          const ap = A[a]; if (!ap) continue
          const [x, y] = P(...pos(a, a === 0 || a === 3 ? EXT - 58 : EXT - 92, 3.6), 3)
          const stopped = veh[a].filter((v) => v.v < 1 && v.s < S_STOP + 1).length
          chip(x, y, [[`${ap.label} · ${Math.round(ap.vph / 60)} veh/min`], [ap.tag ?? `${stopped} waiting · ${Math.round(ap.ratio * 100)}% of peak`, '#94a3b8']], ratioColor(ap.ratio))
        }
      }
      if (props.current.onPhase && now - lastReport > 250) {
        lastReport = now
        const sg = signalState(0)
        const active = sg.active as 0 | 1
        const stA = signalState(active === 0 ? 0 : 2)
        props.current.onPhase({ phase: active, state: stA.st, remaining: stA.rem, tc: tc % sg.C, cycle: sg.C, stopped: [0, 1, 2, 3].map((a) => veh[a].filter((v) => v.v < 1 && v.s < S_STOP + 1).length), served })
      }
    }
    const ro = new ResizeObserver(() => layout())
    ro.observe(box)
    layout()
    // warm start: run 90 s of simulation so queues exist on first paint
    for (let i = 0; i < 90 * 30; i++) step(1 / 30)
    raf = requestAnimationFrame(frame)
    return () => { cancelAnimationFrame(raf); ro.disconnect() }
  }, [height, seed])

  return (
    <div ref={wrap} className={`relative overflow-hidden rounded-2xl ${className ?? ''}`} style={{ height }}>
      <canvas ref={cvs} className="block" />
      {children}
    </div>
  )
}
