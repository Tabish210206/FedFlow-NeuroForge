import { Download, FileJson, FileSpreadsheet, FileText, Table2 } from 'lucide-react'
import { Button, Card } from '../ui'
import { url } from './api'
import { usePilot } from './store'

export function ReportsStep() {
  const { sum, results } = usePilot()
  const ok = !!results
  const items = [
    { what: 'report.md', icon: FileText, t: 'Run report (Markdown)', d: 'Method comparison, settings and the honest limitations in one readable file.', need: true },
    { what: 'comparison.csv', icon: Table2, t: 'Method comparison (CSV)', d: 'MAE, RMSE, MAPE, rounds and bytes for every method and baseline.', need: true },
    { what: 'results.json', icon: FileJson, t: 'Full results (JSON)', d: 'Everything: per-zone, per-sensor and per-horizon metrics and the training history.', need: true },
    { what: 'forecasts.csv', icon: FileSpreadsheet, t: 'Test-period forecasts (CSV)', d: 'Every forecast the federated model made on the held-out period, next to the observed value.', need: true },
    ...(sum?.kind === 'pilot' && sum?.has_data ? [{ what: 'processed.csv', icon: FileSpreadsheet, t: 'Processed dataset (CSV)', d: 'The cleaned, gridded data with zone and train/val/test labels: exactly what was trained on.', need: false }] : []),
  ]
  return (
    <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
      {items.map((x) => (
        <Card key={x.what} title={<span className="flex items-center gap-2"><x.icon size={16} className="text-sky-300" />{x.t}</span>} subtitle={x.d}>
          {x.need && !ok ? <Button variant="ghost" disabled>Needs a completed training run</Button> : <a href={url(`/cities/${sum?.city}/report/${x.what}`)} download><Button><Download size={14} /> Download {x.what}</Button></a>}
        </Card>
      ))}
    </div>
  )
}
