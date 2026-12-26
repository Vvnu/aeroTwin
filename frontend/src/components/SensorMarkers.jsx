import { useEffect, useState } from 'react'
import * as THREE from 'three'

// Loads the sensor positions (unit cube) and the mesh scale factors, then returns the
// positions in blade coordinates: original = unit * size + min (the same scaling as the
// mesh export, see the frontend README).
export function useSensorPositions() {
  const [state, setState] = useState({ status: 'loading', positions: null, error: '' })

  useEffect(() => {
    const controller = new AbortController()

    async function getJson(url) {
      const res = await fetch(url, { signal: controller.signal })
      if (!res.ok) throw new Error(`${url} not found (HTTP ${res.status})`)
      try {
        return await res.json()
      } catch {
        throw new Error(`${url} is missing or is not valid JSON`)
      }
    }

    async function load() {
      try {
        const [sensors, mesh] = await Promise.all([
          getJson('/sensors.json'),
          getJson('/mesh_vertices.json'),
        ])
        const { min, size } = mesh.scale || {}
        if (!Array.isArray(sensors.sensors) || !Array.isArray(min) || !Array.isArray(size)) {
          throw new Error('sensors.json or the mesh scale factors have the wrong shape')
        }
        const positions = sensors.sensors.map((s) => ({
          id: s.id,
          xyz: s.xyz.map((u, k) => u * size[k] + min[k]),
        }))
        setState({ status: 'ready', positions, error: '' })
      } catch (err) {
        if (err.name === 'AbortError') return
        setState({ status: 'error', positions: null, error: err.message })
      }
    }

    load()
    return () => controller.abort()
  }, [])

  return state
}

// One small white sphere per sensor. depthTest is off, so a marker inside the blade is
// still visible through its surface.
export function createSensorGroup(positions) {
  if (!positions || positions.length === 0) return null
  const group = new THREE.Group()
  const geometry = new THREE.SphereGeometry(0.07, 16, 12)
  const material = new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false })
  for (const s of positions) {
    const marker = new THREE.Mesh(geometry, material)
    marker.position.set(s.xyz[0], s.xyz[1], s.xyz[2])
    marker.renderOrder = 10
    marker.name = s.id
    group.add(marker)
  }
  return group
}

export function disposeSensorGroup(group) {
  const first = group.children[0]
  if (first) {
    first.geometry.dispose()
    first.material.dispose()
  }
}

// The show/hide button
export default function SensorMarkers({ state, show, onToggle }) {
  const ready = state.status === 'ready'
  let label = 'Sensors...'
  if (ready) label = `${show ? 'Hide' : 'Show'} sensors (${state.positions.length})`
  else if (state.status === 'error') label = 'Sensors unavailable'
  return (
    <button disabled={!ready} title={state.error || undefined} onClick={() => onToggle(!show)}>
      {label}
    </button>
  )
}