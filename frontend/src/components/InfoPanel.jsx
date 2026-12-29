export default function InfoPanel({
  open,
  onClose,
  ready,
  predictions,
  sensors,
  timeIndex,
  seconds,
  windowSeconds,
  range,
  speed,
  loop,
  vertexCount,
}) {
  if (!open) return null

  const times = ready ? predictions.data.times : []
  const unit = ready && predictions.data.unit ? predictions.data.unit : 'dimensionless'
  const statusColor =
    predictions.status === 'ready'
      ? 'dot-green'
      : predictions.status === 'error'
      ? 'dot-red'
      : 'dot-neutral'

  return (
    <div className="info-backdrop" onClick={onClose}>
      <aside className="info-drawer" onClick={(e) => e.stopPropagation()} aria-label="Project information">
        <div className="info-header">
          <div>
            <h2>AeroTwin Info</h2>
            <p className="info-sub">All project, mesh & live telemetry data</p>
          </div>
          <button className="pill-btn" onClick={onClose} aria-label="Close info panel">
            Close
          </button>
        </div>

        <div className="info-body">
          <section className="info-card">
            <h3>System Status</h3>
            <div className="info-row">
              <span>Predictions</span>
              <span className="status-pill">
                <span className={`dot ${statusColor}`} />
                {predictions.status}
              </span>
            </div>
            <div className="info-row">
              <span>Sensors</span>
              <span className="status-pill">
                <span className={`dot ${sensors.status === 'error' ? 'dot-red' : 'dot-green'}`} />
                {sensors.positions?.length || 0} loaded
              </span>
            </div>
          </section>

          <section className="info-card">
            <h3>Live Telemetry</h3>
            <div className="info-row">
              <span>Window time</span>
              <strong>{seconds.toFixed(1)} s / {windowSeconds} s</strong>
            </div>
            <div className="info-row">
              <span>Frame index</span>
              <strong>{ready ? `${timeIndex + 1} / ${times.length}` : '—'}</strong>
            </div>
            <div className="info-row">
              <span>Temperature range</span>
              <strong>{range.min.toFixed(2)} – {range.max.toFixed(2)}</strong>
            </div>
            <div className="info-row">
              <span>Unit</span>
              <strong>{unit}</strong>
            </div>
            <div className="info-row">
              <span>Playback</span>
              <strong>{speed}x · {loop ? 'Loop on' : 'Loop off'}</strong>
            </div>
          </section>

          <section className="info-card">
            <h3>Blade Mesh & Coordinates</h3>
            <div className="info-row">
              <span>Structure</span>
              <strong>41 rings × 48 pts</strong>
            </div>
            <div className="info-row">
              <span>Total vertices</span>
              <strong>{vertexCount.toLocaleString()}</strong>
            </div>
            <div className="info-row">
              <span>Scaling formula</span>
              <code>orig = unit × size + min</code>
            </div>
            <p className="info-note">
              NACA-style airfoil cross-section with taper, twist, and sweep along the span.
            </p>
          </section>

          <section className="info-card">
            <h3>Sensor Placement Note</h3>
            <p className="info-note">
              All 20 sensor positions come from <code>data/sensor_data.csv</code> via{' '}
              <code>public/sensors.json</code>. Only 4 of 20 lie inside the blade cross-section
              because they were generated across the full unit cube rather than strictly on the surface.
            </p>
          </section>

          <section className="info-card">
            <h3>Model & Inverse Recovery</h3>
            <p className="info-note">
              Physics-Informed Neural Network (PINN) predicting 3D heat conduction. Place{' '}
              <code>public/inverse_result.json</code> to display recovered vs. true thermal diffusivity (α).
            </p>
          </section>
        </div>
      </aside>
    </div>
  )
}
