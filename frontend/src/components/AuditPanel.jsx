import { useApi } from '../api'
import PanelState from './PanelState'

// Physics audit: each check with its result. Pass or fail is always written out, never colour alone.
export default function AuditPanel() {
  const { status, data, error, reload } = useApi('/api/audit')
  if (!data) return <section className="panel"><h2>Physics audit</h2><PanelState status={status} error={error} onRetry={reload} /></section>

  const checks = data.checks ?? []
  const passed = checks.filter((c) => c.pass).length
  const hole = data.payload.hole

  return (
    <section className="panel">
      <h2>Physics audit</h2>
      <p className="panel-sub">
        {checks.length > 0
          ? `${passed} of ${checks.length} checks pass, measured on ${data.payload.n_points?.toLocaleString() ?? 'fresh'} points the model never trained on.`
          : 'No check details are stored for this audit.'}
      </p>
      <ul className="checks">
        {checks.map((c) => (
          <li key={c.name} className={c.pass ? 'check check-pass' : 'check check-fail'}>
            <span className="check-badge">{c.pass ? '✓ PASS' : '✗ FAIL'}</span>
            <span className="check-name">{c.name}</span>
            <span className="check-value">{c.value}</span>
          </li>
        ))}
      </ul>
      {hole?.penalty != null && (
        <p className="panel-note">
          Hole test: with no training points inside a box, the error inside that box is {hole.penalty.toFixed(2)} times the
          error of the normal model. The model still follows the physics where it saw no data.
        </p>
      )}
    </section>
  )
}
