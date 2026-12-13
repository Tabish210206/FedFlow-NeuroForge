import { useEffect, useState } from 'react'
import { Download, FileJson, FileSpreadsheet, FileText, Printer, Server } from 'lucide-react'
import { url } from '../pilot/api'
import { apiState } from '../engine/sources'
import { SCENARIOS, type ScenarioId } from '../engine/insights'
import { Badge, Honest, PageHeader, Panel } from '../ui'
import { useApp } from '../state'

function download(name: string, text: string, mime = 'text/plain') {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([text], { type: mime }))
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 2000)
}
const csv = (rows: (string | number)[][]) => rows.map((r) => r.map((v) => (typeof v === 'string' && /[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v)).join(',')).join('\n')

export default function Reports() {
  const { a, pems, t } = useApp()
  const [api, setApi] = useState<'checking' | 'ok' | 'off'>('checking')
  useEffect(() => { apiState('mumbai').then((s) => setApi(s.ok ? 'ok' : s.reason === 'offline' ? 'off' : 'ok')) }, [])
  const R = a.results

  const benchmarkCsv = () => {
    const rows: (string | number)[][] = [['method', 'private', 'mae_avg', 'rmse_avg', 'mape_avg', 'mae_5min', 'mae_15min', 'mae_30min', 'mae_60min', 'upload_bytes']]
    for (const [k, r] of Object.entries(R.runs)) rows.push([k, r.private ? 'yes' : 'no', r.metrics.avg.mae.toFixed(3), r.metrics.avg.rmse.toFixed(3), r.metrics.avg.mape.toFixed(2), ...['5min', '15min', '30min', '60min'].map((h) => r.metrics[h].mae.toFixed(3)), r.bytes_up ?? 0])
    download('fedflow_pems08_benchmarks.csv', csv(rows), 'text/csv')
  }
  const signalsCsv = () => {
    const sc = pems.signalControl(t)
    const rows: (string | number)[][] = [['time', 'junction', 'zone', 'rank', 'priority_phase', 'pressure', 'adaptive_cycle_s', 'green_ns_s', 'green_ew_s', 'adaptive_delay_s', 'fixed_delay_s', 'saving_pct', 'adaptive_queue_veh', 'fixed_queue_veh']]
    for (const r of sc.junctions) rows.push([sc.time, r.id, r.zone, r.priority_rank, r.priority_phase, r.pressure, r.adaptive.cycle_s, r.adaptive.green_s[0], r.adaptive.green_s[1], r.adaptive.delay_s, r.fixed.delay_s, r.delay_saving_pct, r.adaptive.queue_veh, r.fixed.queue_veh])
    download('fedflow_signal_plans.csv', csv(rows) + `\n# ${sc.label}\n`, 'text/csv')
  }
  const scenariosCsv = () => {
    const rows: (string | number)[][] = [['time', 'junction', 'scenario', 'intensity', 'target', 'congestion_before_pct', 'congestion_after_pct', 'delay_before_s', 'delay_after_s', 'queue_before_veh', 'queue_after_veh', 'travel_before_s', 'travel_after_s', 'replan_saving_pct', 'diverted_vph']]
    for (const j of pems.junctions()) for (const s of Object.keys(SCENARIOS) as ScenarioId[]) {
      const r = pems.whatif(j.id, t, s, undefined, 2, 1)
      rows.push([r.time, j.id, s, r.scenario.intensity, r.scenario.target, r.before.congestion_pct, r.after.congestion_pct, r.before.adaptive.delay_s, r.after.adaptive.delay_s, r.before.adaptive.queue_veh, r.after.adaptive.queue_veh, r.before.travel_time_s, r.after.travel_time_s, r.impact.replan_saving_pct, r.impact.diverted_vph])
    }
    download('fedflow_whatif_all_junctions.csv', csv(rows) + `\n# SIMULATED: trained FedAvg model + Webster/HCM 2000. Assumptions in the app.\n`, 'text/csv')
  }
  const fed = R.runs['FedAvg · GRU'].metrics.avg.mae, cen = R.runs['Centralised · GRU'].metrics.avg.mae, ha = R.runs['Historical average'].metrics.avg.mae
  const summary = `# FedFlow · executive summary\n\nTeam NeuroForge · AIORI 3 Grand Finals · PS-003\n\n## Forecast accuracy (PeMS08, 12 unseen days, 170 sensors)\n- Federated GRU MAE ${fed.toFixed(2)} veh/5 min (centralised ${cen.toFixed(2)}, historical average ${ha.toFixed(2)})\n- ${(100 * (1 - fed / ha)).toFixed(0)}% lower error than the historical average, raw data never leaves a zone\n\n## Communication\n- ${(R.communication.model_bytes / 1024).toFixed(1)} KB per zone per round, ${(R.communication.total_upload_bytes / 1e6).toFixed(1)} MB for ${R.communication.rounds} rounds vs ${(R.communication.raw_data_bytes / 1e6).toFixed(1)} MB raw\n\n## Decision intelligence (simulated)\n- Adaptive signal plans: mean delay saving ${pems.signalControl(t).mean_saving_pct.toFixed(0)}% vs fixed 120 s at ${pems.time(t)}\n- What-if simulator: 6 scenarios, before/after congestion, delay, queue, flow, travel time, neighbour impact\n- Explainability: exact Shapley values, lag attribution, sensitivity, signal-plan reasoning\n\nAll signal results are simulated with Webster/HCM 2000 formulas; no field trial and no hardware control.\n`

  return (
    <div className="space-y-4">
      <PageHeader kicker={<><FileText size={13} /> Reports</>} title="Exports for the jury and for agencies" sub="Every file is generated from the same models and formulas you see in the app, at the current replay time." />
      <div className="grid gap-4 lg:grid-cols-2 xl:grid-cols-3">
        <Panel title="Benchmark results (PeMS08)" icon={<FileSpreadsheet size={14} />} sub="All methods, all horizons, MAE / RMSE / MAPE, bytes uploaded">
          <div className="flex flex-wrap gap-2">
            <button className="btn-dl" onClick={benchmarkCsv}><Download size={14} /> benchmarks.csv</button>
            <a className="btn-dl" href="./data/results.json" download><FileJson size={14} /> results.json</a>
          </div>
        </Panel>
        <Panel title="Signal plans, all junctions" icon={<FileSpreadsheet size={14} />} sub={`At ${pems.time(t)}: cycle, greens, delay and queue, adaptive vs fixed`}>
          <button className="btn-dl" onClick={signalsCsv}><Download size={14} /> signal_plans.csv</button>
        </Panel>
        <Panel title="What-if matrix" icon={<FileSpreadsheet size={14} />} sub="6 scenarios × 8 junctions, before vs after, at the current time">
          <button className="btn-dl" onClick={scenariosCsv}><Download size={14} /> whatif_all_junctions.csv</button>
        </Panel>
        <Panel title="Executive summary" icon={<Printer size={14} />} sub="One page in Markdown; or print this page to PDF from the browser">
          <div className="flex flex-wrap gap-2">
            <button className="btn-dl" onClick={() => download('fedflow_summary.md', summary, 'text/markdown')}><Download size={14} /> summary.md</button>
            <button className="btn-dl" onClick={() => window.print()}><Printer size={14} /> Print</button>
          </div>
        </Panel>
        <Panel title="India Pilot reports (Python API)" icon={<Server size={14} />} sub="Generated by the backend from the uploaded city dataset" right={<Badge tone={api === 'ok' ? 'good' : api === 'off' ? 'warn' : 'default'}>{api === 'ok' ? 'API online' : api === 'off' ? 'API offline' : '…'}</Badge>}>
          {api === 'off' ? <p className="text-[12.5px] text-ink-400">Start <code className="text-cyan-200">python api.py</code> to enable these downloads.</p> : (
            <div className="flex flex-wrap gap-2">
              {['report.md', 'comparison.csv', 'results.json', 'forecasts.csv', 'processed.csv'].map((f) => <a key={f} className="btn-dl" href={url(`/cities/mumbai/report/${f}`)}><Download size={14} /> {f}</a>)}
            </div>
          )}
        </Panel>
      </div>
      <Honest>Benchmark accuracy numbers are measured on held-out data. Signal, scenario and CO₂ numbers are simulated with published formulas and the assumptions listed in the app.</Honest>
    </div>
  )
}
