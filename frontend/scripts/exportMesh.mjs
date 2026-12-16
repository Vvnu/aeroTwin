// Exports the blade vertices, scaled to the unit cube, to public/mesh_vertices.json.
// Run from the frontend folder:  node scripts/exportMesh.mjs
import { writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createBladeGeometry } from '../src/components/bladeGeometry.js'

const here = dirname(fileURLToPath(import.meta.url))
const outPath = resolve(here, '../public/mesh_vertices.json')

// Same default blade the viewer draws, so vertex order matches Blade3D
const geometry = createBladeGeometry()
const pos = geometry.attributes.position
const count = pos.count

// Bounding box per axis
const min = [Infinity, Infinity, Infinity]
const max = [-Infinity, -Infinity, -Infinity]
for (let i = 0; i < count; i++) {
  const p = [pos.getX(i), pos.getY(i), pos.getZ(i)]
  for (let k = 0; k < 3; k++) {
    if (p[k] < min[k]) min[k] = p[k]
    if (p[k] > max[k]) max[k] = p[k]
  }
}
const size = max.map((m, k) => m - min[k])

// Scale each axis to 0..1
const round = (v) => Number(v.toFixed(6))
const vertices = []
for (let i = 0; i < count; i++) {
  vertices.push([
    round((pos.getX(i) - min[0]) / size[0]),
    round((pos.getY(i) - min[1]) / size[1]),
    round((pos.getZ(i) - min[2]) / size[2]),
  ])
}

// Sanity checks: (40 stations + 1) rings x 48 points per ring
const expected = 41 * 48
if (count !== expected) throw new Error(`Expected ${expected} vertices, got ${count}`)
if (vertices.flat().some((v) => v < 0 || v > 1)) throw new Error('Value outside the unit cube')

const output = {
  count,
  order: 'same order as the blade geometry positions in bladeGeometry.js',
  scale: {
    note: 'unit = (original - min) / size, per axis. original = unit * size + min',
    min: min.map(round),
    size: size.map(round),
  },
  vertices,
}

writeFileSync(outPath, JSON.stringify(output))
console.log(`Wrote ${count} vertices to ${outPath}`)
console.log('scale min :', output.scale.min)
console.log('scale size:', output.scale.size)