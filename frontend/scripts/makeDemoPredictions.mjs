// Makes demo predictions at 3 times for every blade vertex.
// Run from the frontend folder:  node scripts/makeDemoPredictions.mjs
import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const mesh = JSON.parse(readFileSync(resolve(here, '../public/mesh_vertices.json'), 'utf8'))
const outPath = resolve(here, '../public/predictions_demo.json')

const times = [0, 5, 10] // seconds
const T_COLD = 300 // K
const T_HOT = 1100 // K

// Heat enters at the tip (y = 1) and spreads towards the root as time passes,
// with one edge of the blade a little hotter than the other.
function field(x, y, t) {
  const depth = 0.12 + 0.5 * (t / 10) // how far the heat has reached from the tip
  const spanPart = Math.exp(-(1 - y) / depth)
  const edgePart = 1 - 0.15 * x
  return Math.min(1, Math.max(0, spanPart * edgePart))
}

const values = times.map((t) =>
  mesh.vertices.map(([x, y]) => Number((T_COLD + (T_HOT - T_COLD) * field(x, y, t)).toFixed(1))),
)

if (values.some((row) => row.length !== mesh.count)) throw new Error('Row length does not match the mesh')

const output = { times, min: T_COLD, max: T_HOT, values }
writeFileSync(outPath, JSON.stringify(output))
console.log(`Wrote ${times.length} times x ${mesh.count} vertices to ${outPath}`)