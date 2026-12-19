import * as THREE from 'three'

// Colour scale from cold (blue) to hot (red). Each stop is [position 0..1, colour].
const STOPS = [
  [0.0, new THREE.Color(0x2b3a8f)],
  [0.25, new THREE.Color(0x1f9fd6)],
  [0.5, new THREE.Color(0x3fc27a)],
  [0.75, new THREE.Color(0xf2d63c)],
  [1.0, new THREE.Color(0xd8352a)],
]

/**
 * Map one scalar value to a colour.
 * Values below min give the cold end, values above max give the hot end.
 */
export function valueToColor(value, min = 0, max = 1, target = new THREE.Color()) {
  const range = max - min
  const t = range > 0 ? Math.min(1, Math.max(0, (value - min) / range)) : 0

  for (let i = 1; i < STOPS.length; i++) {
    if (t <= STOPS[i][0]) {
      const [t0, c0] = STOPS[i - 1]
      const [t1, c1] = STOPS[i]
      return target.copy(c0).lerp(c1, (t - t0) / (t1 - t0))
    }
  }
  return target.copy(STOPS[STOPS.length - 1][1])
}

/**
 * Write one colour per vertex into the geometry's "color" attribute.
 * values must have one number per vertex.
 */
// Write one colour per vertex. values must have one number per vertex.
export function applyVertexColors(geometry, values, min = 0, max = 1) {
  const count = geometry.attributes.position.count
  if (values.length !== count) {
    throw new Error(`Expected ${count} values, got ${values.length}`)
  }
  // Reuse the colour attribute when it exists, so it updates in place
  let attr = geometry.getAttribute('color')
  if (!attr || attr.count !== count) {
    attr = new THREE.Float32BufferAttribute(new Float32Array(count * 3), 3)
    geometry.setAttribute('color', attr)
  }
  const c = new THREE.Color()
  for (let i = 0; i < count; i++) {
    valueToColor(values[i], min, max, c)
    attr.setXYZ(i, c.r, c.g, c.b)
  }
  attr.needsUpdate = true
}

/**
 * Fake temperature field for testing (0 = cold, 1 = hot).
 * Hot at the blade root, cooling towards the tip, with a small
 * variation across the blade so the gradient looks natural.
 */
export function fakeField(geometry) {
  const pos = geometry.attributes.position
  let minY = Infinity
  let maxY = -Infinity
  for (let i = 0; i < pos.count; i++) {
    minY = Math.min(minY, pos.getY(i))
    maxY = Math.max(maxY, pos.getY(i))
  }

  const values = new Float32Array(pos.count)
  for (let i = 0; i < pos.count; i++) {
    const along = (pos.getY(i) - minY) / (maxY - minY)
    const across = 0.5 + 0.5 * Math.sin(pos.getX(i) * 2.0)
    values[i] = 0.9 * (1 - along) + 0.1 * across
  }
  return values
}