import { useEffect, useState } from 'react'
import { CheckCircle2, Info, Server, Settings as Cog, XCircle } from 'lucide-react'
import { API_BASE } from '../pilot/api'
import { Honest, PageHeader, Panel, Segmented, Slider } from '../ui'
import { useApp } from '../state'

export default function Settings() {
  const { settings, setSettings } = useApp()
  const [apiUrl, setApiUrl] = useState(() => { try { return localStorage.getItem('fedflow.api') ?? '' } catch { return '' } })
  const [ping, setPing] = useState<'idle' | 'ok' | 'fail' | 'busy'>('idle')
  const test = async (base: string) => {
    setPing('busy')
    try { const r = await fetch(`${base.replace(/\/$/, '')}/api/health`); setPing(r.ok ? 'ok' : 'fail') } catch { setPing('fail') }
  }
  useEffect(() => { test(API_BASE) }, [])
  const save = () => { try { if (apiUrl.trim()) localStorage.setItem('fedflow.api', apiUrl.trim()); else localStorage.removeItem('fedflow.api') } catch { /* ignore */ } location.reload() }

  return (
    <div className="space-y-4">
      <PageHeader kicker={<><Cog size={13} /> Settings</>} title="Settings" sub="Stored in this browser only." />
      <div className="grid gap-4 lg:grid-cols-2">
        <Panel title="Python API (India Pilot backend)" icon={<Server size={14} />} sub="Leave empty when the app is served by api.py or by `npm run dev` (same origin). Set it when the app is hosted elsewhere, e.g. Netlify.">
          <div className="flex gap-2">
            <input value={apiUrl} onChange={(e) => setApiUrl(e.target.value)} placeholder="http://127.0.0.1:8001" className="flex-1 rounded-lg bg-ink-800 px-3 py-1.5 text-[13px] text-white ring-1 ring-white/10 outline-none focus:ring-cyan-300/50" />
            <button onClick={() => test(apiUrl || API_BASE)} className="rounded-lg bg-white/5 px-3 text-[12.5px] ring-1 ring-white/10 hover:bg-white/10">Test</button>
            <button onClick={save} className="rounded-lg bg-cyan-400/20 px-3 text-[12.5px] font-semibold text-cyan-100 ring-1 ring-cyan-300/40 hover:bg-cyan-400/30">Save & reload</button>
          </div>
          <div className="mt-2 flex items-center gap-2 text-[12px]">
            {ping === 'ok' && <><CheckCircle2 size={14} className="text-emerald-300" /><span className="text-emerald-200">API reachable</span></>}
            {ping === 'fail' && <><XCircle size={14} className="text-rose-300" /><span className="text-rose-200">Not reachable. Is <code>python api.py</code> running? On a hosted site, start it with <code>FEDFLOW_CORS=https://your-site.netlify.app</code>.</span></>}
            {ping === 'busy' && <span className="text-ink-400">Testing…</span>}
            <span className="ml-auto text-ink-400">Active: <code className="text-ink-200">{API_BASE || '(same origin)'}</code></span>
          </div>
        </Panel>
        <Panel title="Digital twin" icon={<Cog size={14} />} sub="How the animated junction is drawn. Data and results do not change.">
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-3 text-[12.5px] text-ink-300">Driving side
              <Segmented<'auto' | 'left' | 'right'> value={settings.drive} onChange={(v) => setSettings({ ...settings, drive: v })} options={[{ value: 'auto', label: 'Auto' }, { value: 'left', label: 'Left (India)' }, { value: 'right', label: 'Right (USA)' }]} />
            </div>
            <div className="flex items-center justify-between gap-3 text-[12.5px] text-ink-300">Vehicle mix
              <Segmented<'auto' | 'india' | 'generic'> value={settings.vehicleMix} onChange={(v) => setSettings({ ...settings, vehicleMix: v })} options={[{ value: 'auto', label: 'Auto' }, { value: 'india', label: 'India (taxi, auto, bus)' }, { value: 'generic', label: 'Generic' }]} />
            </div>
            <Slider label="Animation speed" value={settings.twinSpeed} min={0} max={3} step={0.25} onChange={(v) => setSettings({ ...settings, twinSpeed: v })} format={(v) => (v === 0 ? 'paused' : `${v}×`)} />
            <Slider label="Replay: one 5-minute step every" value={settings.replayMs} min={500} max={6000} step={250} onChange={(v) => setSettings({ ...settings, replayMs: v })} format={(v) => `${(v / 1000).toFixed(2)} s`} />
            <div className="text-[11px] text-ink-400">Auto = right-hand traffic for the PeMS08 (California) replay, left-hand with Indian vehicles for the India Pilot workspace.</div>
          </div>
        </Panel>
        <Panel title="About this build" icon={<Info size={14} />}>
          <ul className="space-y-1 text-[12.5px] text-ink-300">
            <li>Browser engine: trained FedAvg GRU (3,684 parameters) running in JavaScript, same outputs as the Python engine (checked to the last digit).</li>
            <li>Backend: Flask + NumPy federated engine (FedAvg, FedProx, secure aggregation, DP) in <code>ml/</code>.</li>
            <li>Benchmark data: PeMS08, 170 loop detectors, Jul–Aug 2016. India Pilot: your uploaded CSV.</li>
          </ul>
          <Honest>Honesty rules cannot be switched off: synthetic data is always labelled, signal outputs are labelled simulated, and failed jobs report failure.</Honest>
        </Panel>
      </div>
    </div>
  )
}
