// Copies the sensor positions into public/sensors.json and checks them against the blade.
// Run from the frontend folder:  node scripts/exportSensors.mjs
import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const srcPath = resolve(here, '../../data/sensor_data.csv')
const meshPath = resolve(here, '../public/mesh_vertices.json')
const outPath = resolve(here, '../public/sensors.json')

const mesh = JSON.parse(readFileSync(meshPath, 'utf8'))

// Take the first row of every sensor from the CSV
const lines = readFileSync(srcPath, 'utf8').trim().split(/\r?\n/)
const clean = (c) => c.trim().replace(/^"|"$/g, '')
const header = lines[0].split(',').map(clean)
const col = (names) => header.findIndex((h) => names.includes(h.toLowerCase()))
const iId = col(['sensor', 'sensor_id', 'id', 'sensor_name'])
const iX = col(['x'])
const iY = col(['y'])
const iZ = col(['z'])
if ([iId, iX, iY, iZ].some((i) => i < 0)) {
  console.error('Could not find the sensor, x, y and z columns. Header is:', header)
  process.exit(1)
}

const seen = new Map()
for (const line of lines.slice(1)) {
  const cells = line.split(',').map(clean)
  const id = cells[iId]
  if (seen.has(id)) continue
  const xyz = [Number(cells[iX]), Number(cells[iY]), Number(cells[iZ])]
  if (xyz.every(Number.isFinite)) seen.set(id, xyz)
}
const sensors = [...seen].map(([id, xyz]) => ({ id: String(id), xyz }))
if (sensors.length === 0) {
  console.error('No sensor rows found in', srcPath)
  process.exit(1)
}
if (sensors.length !== 20) console.warn(`Warning: expected 20 sensors, found ${sensors.length}`)

const flat = sensors.flatMap((s) => s.xyz)
const lo = Math.min(...flat)
const hi = Math.max(...flat)
console.log(`${sensors.length} sensors, coordinates from ${lo} to ${hi}`)
if (lo < -0.001 || hi > 1.001) {
  console.error('Positions are not in the unit cube (0 to 1), so they cannot use the mesh scaling.')
  process.exit(1)
}

// Is each sensor inside the blade cross-section at its height? (unit-cube coordinates)
const RING = 48
const rings = mesh.vertices.length / RING
function insideRing(ring, px, pz) {
  let c = false
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, , zi] = ring[i]
    const [xj, , zj] = ring[j]
    if (zi > pz !== zj > pz && px < ((xj - xi) * (pz - zi)) / (zj - zi) + xi) c = !c
  }
  return c
}
const outside = sensors.filter((s) => {
  const r = Math.round(s.xyz[1] * (rings - 1))
  return !insideRing(mesh.vertices.slice(r * RING, (r + 1) * RING), s.xyz[0], s.xyz[2])
})
console.log(`${sensors.length - outside.length} of ${sensors.length} sensors are inside the blade cross-section at their height`)
if (outside.length) console.log('Outside:', outside.map((s) => s.id).join(', '))

writeFileSync(
  outPath,
  JSON.stringify({ n_sensors: sensors.length, unit: 'unit cube', source: 'data/sensor_data.csv', sensors }),
)
console.log(`Wrote ${outPath}`)