import * as THREE from 'three'

/**
 * Procedural turbine blade.
 * The blade grows along the +Y axis (root at y = 0, tip at y = span).
 * Every "station" along the span is an airfoil ring that is scaled (taper),
 * rotated (twist) and shifted (sweep), then neighbouring rings are joined
 * with triangles.
 */

// Airfoil outline as a closed ring of [x, y] points. x runs 0 (leading edge) to 1 (trailing edge).
function airfoilRing(points, thickness, camber) {
  const upper = []
  const lower = []

  for (let i = 0; i <= points; i++) {
    const x = 0.5 * (1 - Math.cos((Math.PI * i) / points)) // cosine spacing: more points near the edges
    // NACA style half thickness
    const yt =
      5 * thickness *
      (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    const yc = camber * 4 * x * (1 - x) // simple parabolic camber line
    upper.push([x, yc + yt])
    lower.push([x, yc - yt])
  }

  // upper: leading edge -> trailing edge, lower: trailing edge -> leading edge (without repeating the two end points)
  const ring = [...upper]
  for (let i = points - 1; i >= 1; i--) ring.push(lower[i])
  return ring // length = 2 * points
}

export function createBladeGeometry({
  span = 6, // blade length
  stations = 40, // rings along the span
  profilePoints = 24, // points on each half of the airfoil
  rootChord = 1.6,
  tipChord = 0.7,
  rootTwist = 0.55, // radians
  tipTwist = -0.35, // radians
  sweep = 0.6, // sideways bend at the tip
  thickness = 0.12,
  camber = 0.05,
} = {}) {
  const ring = airfoilRing(profilePoints, thickness, camber)
  const ringSize = ring.length

  const positions = []
  const uvs = []

  for (let s = 0; s <= stations; s++) {
    const t = s / stations
    const chord = THREE.MathUtils.lerp(rootChord, tipChord, t)
    const twist = THREE.MathUtils.lerp(rootTwist, tipTwist, t)
    const cos = Math.cos(twist)
    const sin = Math.sin(twist)

    for (let k = 0; k < ringSize; k++) {
      const u = (ring[k][0] - 0.35) * chord // chordwise, rotated around 35% chord
      const v = ring[k][1] * chord // thickness direction

      const x = u * cos - v * sin + sweep * t * t
      const z = u * sin + v * cos
      const y = t * span

      positions.push(x, y, z)
      uvs.push(k / ringSize, t)
    }
  }

  const indices = []
  for (let s = 0; s < stations; s++) {
    for (let k = 0; k < ringSize; k++) {
      const a = s * ringSize + k
      const b = s * ringSize + ((k + 1) % ringSize)
      const c = (s + 1) * ringSize + k
      const d = (s + 1) * ringSize + ((k + 1) % ringSize)
      indices.push(a, b, c, b, d, c)
    }
  }

  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2))
  geometry.setIndex(indices)
  geometry.computeVertexNormals()
  return geometry
}