// App-wide state: the replay cursor (shared by Home, Simulations, Explainability and Signal Control), the selected
// junction and the user settings (stored in localStorage).
import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import type { Assets } from './engine/data'
import { loadGRU } from './engine/models'
import { DEFAULT_T, PemsInsights } from './engine/insights'

export type Settings = { drive: 'auto' | 'left' | 'right'; twinSpeed: number; replayMs: number; vehicleMix: 'auto' | 'india' | 'generic' }
const DEFAULTS: Settings = { drive: 'auto', twinSpeed: 1, replayMs: 2500, vehicleMix: 'auto' }

export function loadSettings(): Settings {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem('fedflow.settings') || '{}') } } catch { return DEFAULTS }
}

type Ctx = {
  a: Assets
  pems: PemsInsights
  t: number; setT: (v: number | ((p: number) => number)) => void
  playing: boolean; setPlaying: (v: boolean) => void
  junction: string; setJunction: (v: string) => void
  settings: Settings; setSettings: (s: Settings) => void
}
const AppCtx = createContext<Ctx | null>(null)

export function AppState({ a, children }: { a: Assets; children: ReactNode }) {
  const pems = useMemo(() => new PemsInsights(a, loadGRU(a.gru.federated.weights, a.gru.federated.norm)), [a])
  const [t, setT] = useState(DEFAULT_T)
  const [playing, setPlaying] = useState(false)
  const [junction, setJunction] = useState('Z0')
  const [settings, setSettingsState] = useState<Settings>(loadSettings)
  const setSettings = (s: Settings) => { setSettingsState(s); try { localStorage.setItem('fedflow.settings', JSON.stringify(s)) } catch { /* private mode */ } }
  useEffect(() => {
    if (!playing) return
    const id = setInterval(() => setT((v) => (v + 1 >= pems.maxT ? 12 : v + 1)), Math.max(400, settings.replayMs))
    return () => clearInterval(id)
  }, [playing, pems, settings.replayMs])
  const v = useMemo(() => ({ a, pems, t, setT, playing, setPlaying, junction, setJunction, settings, setSettings }), [a, pems, t, playing, junction, settings])
  return <AppCtx.Provider value={v}>{children}</AppCtx.Provider>
}

export function useApp() {
  const c = useContext(AppCtx)
  if (!c) throw new Error('useApp outside AppState')
  return c
}

/** Navigate inside the hash router: page[/sub][?query]. */
export const go = (route: string) => { location.hash = route }
