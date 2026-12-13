import { useEffect, useState, type ReactNode } from 'react'
import { Activity, BarChart3, Boxes, BrainCircuit, FileText, House as HomeIcon, LineChart, Loader2, Map as MapIcon, MapPin, Menu, Settings as SettingsIcon, ShieldCheck, Sparkles, TrafficCone, Wand2 } from 'lucide-react'
import clsx from 'clsx'
import { loadAssets, type Assets } from './engine/data'
import { AppState } from './state'
import CommandCentre from './pages/CommandCentre'
import Studio from './pages/Studio'
import Forecasts from './pages/Forecasts'
import SignalPlanner from './pages/SignalPlanner'
import Privacy from './pages/Privacy'
import Benchmarks from './pages/Benchmarks'
import Architecture from './pages/Architecture'
import IndiaPilot from './pages/IndiaPilot'
import Home from './pages/Home'
import Simulations from './pages/Simulations'
import Explainability from './pages/Explainability'
import SignalControl from './pages/SignalControl'
import Reports from './pages/Reports'
import Settings from './pages/Settings'
import { LiveDot } from './ui'

type Sub = { id: string; label: string; icon: typeof Activity }
type NavItem = { id: string; label: string; icon: typeof Activity; subs?: Sub[]; group?: string }
const NAV: NavItem[] = [
  { id: 'home', label: 'Home', icon: HomeIcon, group: 'Operate' },
  { id: 'twin', label: 'Digital Twin', icon: MapIcon, subs: [{ id: 'network', label: 'City network', icon: Activity }, { id: 'forecasts', label: 'Forecasts', icon: LineChart }] },
  { id: 'signals', label: 'Signal Control', icon: TrafficCone, subs: [{ id: 'control', label: 'Adaptive control', icon: TrafficCone }, { id: 'planner', label: 'Signal planner', icon: Activity }] },
  { id: 'sim', label: 'Simulations', icon: Wand2, group: 'Analyse' },
  { id: 'xai', label: 'Explainability', icon: Sparkles },
  { id: 'fl', label: 'Federated Learning', icon: BrainCircuit, group: 'Learn', subs: [{ id: 'studio', label: 'Federated Studio', icon: BrainCircuit }, { id: 'privacy', label: 'Privacy & Security', icon: ShieldCheck }, { id: 'bench', label: 'Benchmarks', icon: BarChart3 }, { id: 'arch', label: 'Architecture', icon: Boxes }] },
  { id: 'india', label: 'India Pilot', icon: MapPin },
  { id: 'reports', label: 'Reports', icon: FileText, group: 'System' },
  { id: 'settings', label: 'Settings', icon: SettingsIcon },
]
// old tab ids keep working (bookmarks, the README, the presenter guide)
const LEGACY: Record<string, string> = { command: 'twin/network', studio: 'fl/studio', forecast: 'twin/forecasts', privacy: 'fl/privacy', bench: 'fl/bench', arch: 'fl/arch' }

function parseHash() {
  let h = decodeURIComponent(location.hash.slice(1)) || 'home'
  const [path] = h.split('?')
  if (LEGACY[path]) h = LEGACY[path]
  const [p, q = ''] = h.split('?')
  const [page, sub] = p.split('/')
  const item = NAV.find((n) => n.id === page) ?? NAV[0]
  return { page: item.id, sub: item.subs ? (item.subs.find((s) => s.id === sub)?.id ?? item.subs[0].id) : '', query: new URLSearchParams(q) }
}

function Logo() {
  return (
    <svg width="34" height="34" viewBox="0 0 32 32" aria-hidden>
      <defs><linearGradient id="lg" x1="0" x2="1" y1="0" y2="1"><stop offset="0" stopColor="#22d3ee" /><stop offset="1" stopColor="#a78bfa" /></linearGradient></defs>
      <circle cx="16" cy="16" r="4.5" fill="url(#lg)" />
      {[0, 72, 144, 216, 288].map((a) => {
        const x = 16 + 11 * Math.cos((a * Math.PI) / 180), y = 16 + 11 * Math.sin((a * Math.PI) / 180)
        return <g key={a}><line x1="16" y1="16" x2={x} y2={y} stroke="url(#lg)" strokeWidth="1.6" opacity=".7" /><circle cx={x} cy={y} r="2.6" fill="#040814" stroke="url(#lg)" strokeWidth="1.6" /></g>
      })}
    </svg>
  )
}

function Clock() {
  const [now, setNow] = useState(() => new Date())
  useEffect(() => { const id = setInterval(() => setNow(new Date()), 1000); return () => clearInterval(id) }, [])
  return <span className="num">{now.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</span>
}

export default function App() {
  const [assets, setAssets] = useState<Assets | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [route, setRoute] = useState(parseHash)
  const [collapsed, setCollapsed] = useState(() => window.innerWidth < 1440)
  useEffect(() => { loadAssets().then(setAssets).catch((e) => setErr(String(e))) }, [])
  useEffect(() => {
    const f = () => setRoute(parseHash())
    window.addEventListener('hashchange', f)
    return () => window.removeEventListener('hashchange', f)
  }, [])
  const nav = (id: string, sub?: string) => { location.hash = sub ? `${id}/${sub}` : id }
  const item = NAV.find((n) => n.id === route.page)!

  let body: ReactNode = null
  if (assets) {
    const a = assets
    const r = route
    body = {
      home: <Home />,
      twin: r.sub === 'forecasts' ? <Forecasts a={a} /> : <CommandCentre a={a} />,
      signals: r.sub === 'planner' ? <SignalPlanner a={a} /> : <SignalControl query={r.query} />,
      sim: <Simulations query={r.query} />,
      xai: <Explainability query={r.query} />,
      fl: { studio: <Studio a={a} />, privacy: <Privacy a={a} />, bench: <Benchmarks a={a} />, arch: <Architecture a={a} /> }[r.sub] ?? <Studio a={a} />,
      india: <IndiaPilot />,
      reports: <Reports />,
      settings: <Settings />,
    }[r.page]
  }

  return (
    <div className="flex min-h-full">
      <aside className={clsx('sticky top-0 z-30 flex h-screen shrink-0 flex-col border-r border-cyan-300/10 bg-[#050b1c]/90 backdrop-blur-xl transition-all', collapsed ? 'w-[68px]' : 'w-[232px]')}>
        <div className="flex items-center gap-2.5 px-4 py-4">
          <Logo />
          {!collapsed && (
            <div className="leading-tight">
              <div className="font-[family-name:var(--font-display)] text-[17px] font-semibold tracking-tight text-white">NeuroForge</div>
              <div className="text-[10.5px] font-medium tracking-wide text-cyan-300/80">FedFlow · traffic intelligence</div>
            </div>
          )}
        </div>
        <nav className="flex-1 space-y-0.5 overflow-y-auto px-2.5 pb-4">
          {NAV.map((n) => (
            <div key={n.id}>
              {n.group && !collapsed && <div className="px-2.5 pb-1 pt-4 text-[10px] font-semibold uppercase tracking-[.14em] text-ink-400/70">{n.group}</div>}
              {n.group && collapsed && <div className="mx-3 my-2 h-px bg-white/5" />}
              <button onClick={() => nav(n.id)} title={n.label}
                className={clsx('group relative flex w-full items-center gap-3 rounded-xl px-2.5 py-2 text-left text-[13px] font-medium transition',
                  route.page === n.id ? 'bg-gradient-to-r from-cyan-400/15 to-transparent text-white' : 'text-ink-300 hover:bg-white/5 hover:text-white')}>
                {route.page === n.id && <span className="absolute left-0 top-1.5 h-[calc(100%-12px)] w-[3px] rounded-r bg-cyan-300 shadow-[0_0_12px_#22d3ee]" />}
                <n.icon size={18} className={route.page === n.id ? 'text-cyan-300' : ''} />
                {!collapsed && <span className="truncate">{n.label}</span>}
                {!collapsed && n.id === 'india' && <span className="ml-auto rounded bg-orange-400/15 px-1.5 text-[9.5px] font-semibold text-orange-300">IN</span>}
              </button>
              {!collapsed && n.subs && route.page === n.id && (
                <div className="ml-6 mt-0.5 space-y-0.5 border-l border-white/10 pl-2">
                  {n.subs.map((s) => (
                    <button key={s.id} onClick={() => nav(n.id, s.id)} className={clsx('block w-full rounded-lg px-2.5 py-1.5 text-left text-[12.5px] transition', route.sub === s.id ? 'text-cyan-200' : 'text-ink-400 hover:text-ink-200')}>{s.label}</button>
                  ))}
                </div>
              )}
            </div>
          ))}
        </nav>
        <div className="border-t border-white/5 p-3">
          <button onClick={() => setCollapsed((c) => !c)} className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-[12px] text-ink-400 hover:bg-white/5 hover:text-white"><Menu size={16} />{!collapsed && 'Collapse'}</button>
        </div>
      </aside>

      <div className="min-w-0 flex-1">
        <header className="sticky top-0 z-20 border-b border-cyan-300/10 bg-[#040814]/80 backdrop-blur-xl">
          <div className="flex items-center gap-4 px-5 py-2.5">
            <div className="flex min-w-0 items-center gap-2 text-[13px]">
              <span className="text-ink-400">FedFlow</span><span className="text-ink-400/50">/</span><span className="font-medium text-white">{item.label}</span>
              {item.subs && <><span className="text-ink-400/50">/</span><span className="text-cyan-200">{item.subs.find((s) => s.id === route.sub)?.label}</span></>}
            </div>
            {item.subs && (
              <div className="ml-2 hidden gap-1 md:flex">
                {item.subs.map((s) => (
                  <button key={s.id} onClick={() => nav(item.id, s.id)} className={clsx('rounded-lg px-2.5 py-1 text-[12px] font-medium transition', route.sub === s.id ? 'bg-cyan-400/15 text-cyan-100 ring-1 ring-cyan-300/30' : 'text-ink-400 hover:bg-white/5 hover:text-ink-200')}>{s.label}</button>
                ))}
              </div>
            )}
            <div className="ml-auto flex items-center gap-4 text-[12px] text-ink-400">
              <span className="hidden items-center gap-2 lg:flex"><LiveDot /> 8 federated zones · 170 sensors</span>
              <span className="hidden items-center gap-1.5 rounded-lg bg-white/5 px-2.5 py-1 ring-1 ring-white/10 sm:flex">IST <Clock /></span>
            </div>
          </div>
        </header>
        <main className="mx-auto max-w-[1720px] px-5 py-5">
          {err && <div className="card p-6 text-red-300">Could not load data: {err}</div>}
          {!assets && !err && <div className="flex h-[70vh] flex-col items-center justify-center gap-3 text-ink-400"><Loader2 className="animate-spin" /> Loading network, sensors and trained models…</div>}
          {assets && <AppState a={assets}><div key={`${route.page}/${route.sub}`} className="page-in">{body}</div></AppState>}
        </main>
        <footer className="mx-auto max-w-[1720px] px-5 pb-8 pt-2 text-[11px] text-ink-400">
          NeuroForge · FedFlow · AIORI 3 Grand Finals, IIT Jammu · Benchmark data: Caltrans PeMS District 8 (PeMS08), 170 loop detectors, Jul–Aug 2016 · Browser tabs replay the benchmark with the trained federated model · India Pilot runs on the Python backend · Signal recommendations are simulated, not connected to signal hardware.
        </footer>
      </div>
    </div>
  )
}
