import { apiGet } from './api'

// 21 time steps from 0 to 1 (the model's time axis, shown as a 10 s window)
export const FRAME_TIMES = Array.from({ length: 21 }, (_, i) => i / 20)

export const SOURCES = [
  { id: 'pinn', label: 'PINN' },
  { id: 'exact', label: 'Exact solution' },
  { id: 'fd', label: 'Finite difference' },
  { id: 'diff', label: 'PINN minus FD' },
]

const UNITS = {
  pinn: 'dimensionless (start shape peaks at 1)',
  exact: 'dimensionless (start shape peaks at 1)',
  fd: 'dimensionless (start shape peaks at 1)',
  diff: 'PINN minus finite difference',
}

// Ask the backend for one frame per time step and return them in the shape of predictions.json:
// { times, values (one row per time, one number per blade vertex), min, max, unit, origin }
export async function loadBackendFrames(source, signal) {
  const frames = await Promise.all(
    FRAME_TIMES.map((t) => apiGet(`/api/frame?t=${t}&source=${source}`, signal)),
  )
  let min = frames[0].range[0]
  let max = frames[0].range[1]
  if (source === 'diff') {
    // the backend range is per frame, use one symmetric range for the whole movie
    const m = Math.max(...frames.map((f) => Math.max(...f.values.map(Math.abs))), 1e-6)
    min = -m
    max = m
  }
  return {
    times: FRAME_TIMES,
    values: frames.map((f) => f.values),
    min,
    max,
    unit: UNITS[source],
    origin: 'backend',
    computeMs: frames.reduce((sum, f) => sum + f.compute_ms, 0),
  }
}
