import { useEffect, useState } from 'react'

// Reads inverse_result.json: {"alpha_true": 0.05, "alpha_final": x, "history": [[step, alpha], ...]}
function checkResult(d) {
  const okHistory =
    d &&
    Array.isArray(d.history) &&
    d.history.length >= 2 &&
    d.history.every((p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite))
  if (!okHistory || !Number.isFinite(d.alpha_true) || !Number.isFinite(d.alpha_final)) {
    return 'inverse_result.json needs alpha_true, alpha_final and a history of [step, alpha] pairs'
  }
  return null
}

async function getResult(url, signal) {
  const res = await fetch(url, { signal })
  if (!res.ok) throw new Error(`${url} not found (HTTP ${res.status})`)
  let data
  try {
    data = await res.json()
  } catch {
    throw new Error(`${url} is missing or is not valid JSON`)
  }
  const problem = checkResult(data)
  if (problem) throw new Error(problem)
  return data
}

// A small line chart of alpha against training step, with the true alpha as a dashed line
function AlphaChart({ history, alphaTrue }) {
  const W = 272
  const H = 110
  const L = 36
  const R = 6
  const T = 8
  const B = 20
  const steps = history.map((p) => p[0])
  const alphas = history.map((p) => p[1])
  const xMax = Math.max(...steps) || 1
  const lo = Math.min(...alphas, alphaTrue)
  const hi = Math.max(...alphas, alphaTrue)
  const pad = (hi - lo) * 0.08 || 0.001
  const yMin = lo - pad
  const yMax = hi + pad
  const x = (s) => L + (s / xMax) * (W - L - R)
  const y = (a) => T + (1 - (a - yMin) / (yMax - yMin)) * (H - T - B)
  const points = history.map(([s, a]) => `${x(s)},${y(a)}`).join(' ')
  const label = { fontSize: 8, fill: '#8fa3c4' }

  return (
    <svg className="alpha-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Alpha against training step">
      <line x1={L} y1={T} x2={L} y2={H - B} stroke="#2c3d60" />
      <line x1={L} y1={H - B} x2={W - R} y2={H - B} stroke="#2c3d60" />
      <line x1={L} y1={y(alphaTrue)} x2={W - R} y2={y(alphaTrue)} stroke="#6fa8ff" strokeDasharray="4 3" />
      <polyline points={points} fill="none" stroke="#f2d233" strokeWidth="1.8" />
      <text x={L - 4} y={T + 4} textAnchor="end" {...label}>{yMax.toFixed(3)}</text>
      <text x={L - 4} y={H - B} textAnchor="end" {...label}>{yMin.toFixed(3)}</text>
      <text x={L} y={H - 6} {...label}>0</text>
      <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle" {...label}>training step</text>
      <text x={W - R} y={H - 6} textAnchor="end" {...label}>{xMax}</text>
    </svg>
  )
}

export default function AlphaPanel() {
  const [state, setState] = useState({ status: 'loading', data: null, source: '', error: '' })

  // Use the real file if it is there, otherwise the labelled demo file, otherwise show a message
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller

    async function load() {
      try {
        const data = await getResult('/inverse_result.json', signal)
        setState({ status: 'ready', data, source: 'real', error: '' })
      } catch (err) {
        if (err.name === 'AbortError') return
        try {
          const demo = await getResult('/inverse_result_demo.json', signal)
          setState({ status: 'ready', data: demo, source: 'demo', error: err.message })
        } catch (demoErr) {
          if (demoErr.name === 'AbortError') return
          setState({ status: 'error', data: null, source: '', error: err.message })
        }
      }
    }

    load()
    return () => controller.abort()
  }, [])

  const { data } = state
  const errorPct =
    data && data.alpha_true !== 0
      ? ((Math.abs(data.alpha_final - data.alpha_true) / data.alpha_true) * 100).toFixed(1)
      : '-'

  return (
    <div className="alpha-panel">
      <div className="alpha-title">Recovered alpha</div>
      {state.status === 'loading' && <p className="alpha-note">Loading inverse_result.json...</p>}
      {state.status === 'error' && (
        <p className="alpha-msg">
          Recovered alpha is not available. {state.error}. The inverse export (ml/export_inverse.py)
          writes inverse_result.json to frontend/public/.
        </p>
      )}
      {state.status === 'ready' && (
        <>
          <div className="alpha-rows">
            <span>True alpha</span>
            <span>{data.alpha_true.toFixed(4)}</span>
            <span>Recovered alpha</span>
            <span>{data.alpha_final.toFixed(4)}</span>
            <span>Error</span>
            <span>{errorPct} %</span>
          </div>
          <AlphaChart history={data.history} alphaTrue={data.alpha_true} />
          <p className="alpha-legend">Yellow: alpha during training. Dashed blue: true alpha.</p>
          {state.source === 'demo' && <p className="alpha-note">Demo data. {state.error}.</p>}
        </>
      )}
    </div>
  )
}