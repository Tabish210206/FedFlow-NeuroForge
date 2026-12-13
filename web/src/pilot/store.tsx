import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from 'react'
import { api, type CityConfig, type Job, type Quality, type Results, type Summary, type Upload, type Validation } from './api'

type City = { id: string; label: string; kind: string; provenance: string; has_data: boolean; sensors: number | null; trained: string[] }

export type Pilot = {
  city: string; cities: City[]; sum: Summary | null; upload: Upload | null; cfg: CityConfig | null; validation: Validation | null
  quality: Quality | null; results: Results | null; job: Job | null; err: string | null; busy: string
  setCity: (c: string) => void; setErr: (e: string | null) => void; setBusy: (b: string) => void; setCfg: (c: CityConfig | null) => void
  setUpload: (u: Upload | null) => void; setValidation: (v: Validation | null) => void
  refresh: () => Promise<Summary | null>; setSum: (s: Summary) => void; startTraining: (body: Record<string, unknown>) => Promise<void>; cancel: () => Promise<void>
  quickstart: (body: Record<string, unknown>) => Promise<void>
  run: <T>(fn: () => Promise<T>, busy?: string) => Promise<T | undefined>
}
const Ctx = createContext<Pilot | null>(null)
export const usePilot = () => {
  const c = useContext(Ctx)
  if (!c) throw new Error('usePilot outside provider')
  return c
}

export function PilotProvider({ children }: { children: ReactNode }) {
  const [city, setCityRaw] = useState('mumbai')
  const [cities, setCities] = useState<City[]>([])
  const [sum, setSum] = useState<Summary | null>(null)
  const [upload, setUpload] = useState<Upload | null>(null)
  const [cfg, setCfg] = useState<CityConfig | null>(null)
  const [validation, setValidation] = useState<Validation | null>(null)
  const [quality, setQuality] = useState<Quality | null>(null)
  const [results, setResults] = useState<Results | null>(null)
  const [job, setJob] = useState<Job | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState('')
  const cityRef = useRef(city)

  const loadAll = useCallback(async (c: string) => {
    const s = await api<Summary>(`/cities/${c}`)
    if (cityRef.current !== c) return s
    setSum(s)
    setQuality(s.has_data ? await api<Quality>(`/cities/${c}/quality`).catch(() => null) : null)
    setResults(s.trained?.length ? await api<Results>(`/cities/${c}/results`).catch(() => null) : null)
    return s
  }, [])

  const refresh = useCallback(async () => {
    try { return await loadAll(cityRef.current) } catch (e) { setErr((e as Error).message); return null }
  }, [loadAll])

  useEffect(() => {
    api<City[]>('/cities').then(setCities).catch((e) => setErr(e.message))
  }, [])
  useEffect(() => {
    cityRef.current = city
    setSum(null); setUpload(null); setCfg(null); setValidation(null); setQuality(null); setResults(null); setJob(null); setErr(null)
    loadAll(city).catch((e) => setErr(e.message))
  }, [city, loadAll])

  // ---- training job polling: lives here, so it survives switching between sections
  const jobId = job?.id
  const jobLive = job?.status === 'running' || job?.status === 'queued'
  useEffect(() => {
    if (!jobId || !jobLive) return
    let stop = false
    let since = 0
    const tick = async () => {
      while (!stop) {
        try {
          const j = await api<Job>(`/jobs/${jobId}?since=${since}`)
          since = j.next
          setJob((prev) => (prev && prev.id === jobId ? { ...prev, ...j, events: j.events.length ? prev.events.concat(j.events) : prev.events } : prev))
          if (j.status === 'done' || j.status === 'failed' || j.status === 'cancelled') {
            if (j.status === 'done' && j.result) setResults(j.result)
            await refresh()
            return
          }
        } catch (e) {
          setErr((e as Error).message)
          return
        }
        await new Promise((r) => setTimeout(r, 350))
      }
    }
    tick()
    return () => { stop = true }
  }, [jobId, jobLive, refresh])

  const startTraining = useCallback(async (body: Record<string, unknown>) => {
    setErr(null)
    const r = await api<{ job: string; status: Job['status'] }>(`/cities/${cityRef.current}/train`, { json: body })
    setJob({ id: r.job, status: 'queued', error: null, config: body as Job['config'], events: [], next: 0, elapsed_s: 0, result: null })
  }, [])
  const cancel = useCallback(async () => { if (job) await api(`/jobs/${job.id}`, { method: 'DELETE' }) }, [job])
  const quickstart = useCallback(async (body: Record<string, unknown>) => {
    setErr(null)
    const r = await api<{ job: string; status: Job['status']; summary: Summary }>(`/cities/${cityRef.current}/quickstart`, { json: body })
    setUpload(null); setCfg(null); setValidation(null); setResults(null)
    setSum(r.summary)
    api<Quality>(`/cities/${cityRef.current}/quality`).then(setQuality).catch(() => setQuality(null))
    setJob({ id: r.job, status: 'queued', error: null, config: body as Job['config'], events: [], next: 0, elapsed_s: 0, result: null })
  }, [])

  const run = useCallback(async <T,>(fn: () => Promise<T>, b = '') => {
    setErr(null); if (b) setBusy(b)
    try { return await fn() } catch (e) { setErr((e as Error).message); return undefined } finally { if (b) setBusy('') }
  }, [])

  const setSumAndQuality = useCallback((s: Summary) => {
    setSum(s)
    if (s.has_data) api<Quality>(`/cities/${s.city}/quality`).then(setQuality).catch(() => setQuality(null))
    else setQuality(null)
    if (!s.trained?.length) setResults(null)
  }, [])

  const value: Pilot = { city, cities, sum, upload, cfg, validation, quality, results, job, err, busy, setCity: setCityRaw, setErr, setBusy, setCfg, setUpload, setValidation,
    refresh, setSum: setSumAndQuality, startTraining, cancel, run, quickstart }
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}
