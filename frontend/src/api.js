import { useCallback, useEffect, useState } from 'react'

// Where the FastAPI backend runs. Override with VITE_API_URL (for example in frontend/.env.local).
export const API_BASE = (import.meta.env.VITE_API_URL ?? 'http://localhost:8000').replace(/\/$/, '')

const START_HINT = 'Start it from the repo root with: uvicorn backend.app:create_app --factory --port 8000'

// GET a JSON endpoint. Throws an Error whose message says what to do about it.
export async function apiGet(path, signal) {
  let res
  try {
    res = await fetch(`${API_BASE}${path}`, { signal })
  } catch (err) {
    if (err.name === 'AbortError') throw err
    throw new Error(`Backend not reachable at ${API_BASE}. ${START_HINT}`)
  }
  if (!res.ok) {
    let detail = ''
    try {
      detail = (await res.json()).detail ?? ''
    } catch {
      // the body was not JSON, the status code is enough
    }
    throw new Error(`${path}: ${detail || `HTTP ${res.status}`}`)
  }
  try {
    return await res.json()
  } catch {
    throw new Error(`${path}: the backend did not return valid JSON`)
  }
}

// Load one endpoint. Pass null to skip. While reloading, the previous data stays in place.
// Returns { status: 'idle' | 'loading' | 'ready' | 'error', data, error, reload }.
export function useApi(path) {
  const [state, setState] = useState({ status: path ? 'loading' : 'idle', data: null, error: '' })
  const [tick, setTick] = useState(0)

  useEffect(() => {
    if (!path) return undefined
    const controller = new AbortController()
    apiGet(path, controller.signal)
      .then((data) => setState({ status: 'ready', data, error: '' }))
      .catch((err) => {
        if (err.name !== 'AbortError') setState({ status: 'error', data: null, error: err.message })
      })
    return () => controller.abort()
  }, [path, tick])

  const reload = useCallback(() => {
    setState((s) => ({ ...s, status: 'loading' }))
    setTick((t) => t + 1)
  }, [])

  return { ...state, reload }
}
