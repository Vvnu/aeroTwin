import { useApi } from '../api'
import LineChart from './charts/LineChart'
import PanelState from './PanelState'

const BLUE = '#338ced' // categorical slot 1 on the dark surface

// Inverse problem result, read from the backend: how the estimate of the thermal diffusivity alpha moved
// during training, with hover and a table view. (AlphaPanel.jsx is the compact version for the blade page,
// it reads inverse_result.json from frontend/public.)
export default function AlphaHistoryPanel() {
  const { status, data, error, reload } = useApi('/api/inverse')
  if (!data) return <section className="panel"><h2>Inverse problem: finding alpha</h2><PanelState status={status} error={error} onRetry={reload} /></section>

  const r = data.payload
  const trueAlpha = r.alpha_true
  const est = r.alpha_final
  const relErr = r.scores?.alpha_rel_error ?? Math.abs(est - trueAlpha) / trueAlpha
  const side = est < trueAlpha ? 'below' : 'above'
  const points = (r.history ?? []).map(([x, y]) => ({ x, y }))

  return (
    <section className="panel">
      <h2>Inverse problem: finding alpha</h2>
      <p className="panel-sub">
        The model starts from a wrong guess ({r.alpha_start}) and learns alpha from sensor readings.
      </p>
      <div className="stats">
        <div className="stat">
          <span className="stat-label">Recovered alpha</span>
          <span className="stat-value">{est.toFixed(4)}</span>
        </div>
        <div className="stat">
          <span className="stat-label">True alpha</span>
          <span className="stat-value">{trueAlpha.toFixed(4)}</span>
        </div>
        <div className="stat">
          <span className="stat-label">Error</span>
          <span className="stat-value">{(relErr * 100).toFixed(1)}%</span>
          <span className="stat-note">{side} the true value</span>
        </div>
      </div>
      <LineChart
        title="Estimate of alpha during training"
        series={[{ name: 'Estimated alpha', color: BLUE, mode: 'line', points }]}
        refLines={[{ y: trueAlpha, label: `true ${trueAlpha.toFixed(3)}` }]}
        xLabel="Training step"
        yLabel="alpha"
        yFormat={(v) => v.toFixed(3)}
        xFormat={(v) => String(Math.round(v))}
      />
      <p className="panel-note">
        Trained on synthetic sensor readings. The true alpha is used only to score the result, never in training.
        {r.scores?.heldout_sensor_rmse != null && ` Held-out sensor error: ${r.scores.heldout_sensor_rmse.toFixed(4)}.`}
      </p>
    </section>
  )
}
