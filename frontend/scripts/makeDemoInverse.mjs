// Makes a demo inverse_result_demo.json: alpha recovered from a wrong starting value.
// Run from the frontend folder:  node scripts/makeDemoInverse.mjs
import { writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const outPath = resolve(dirname(fileURLToPath(import.meta.url)), '../public/inverse_result_demo.json')

const ALPHA_TRUE = 0.05
const ALPHA_START = 0.02 // the solver starts from 0.02 (and from 0.2) in the plan
const OFFSET = 0.0004 // a small leftover error, so the demo is not perfect
const STEPS = 3000

const history = []
for (let step = 0; step <= STEPS; step += 100) {
  const alpha = ALPHA_TRUE + OFFSET + (ALPHA_START - ALPHA_TRUE - OFFSET) * Math.exp(-step / 500)
  history.push([step, Number(alpha.toFixed(5))])
}

const alphaFinal = history[history.length - 1][1]
writeFileSync(outPath, JSON.stringify({ alpha_true: ALPHA_TRUE, alpha_final: alphaFinal, history }))
console.log(`Wrote ${history.length} points, alpha_final ${alphaFinal}, to ${outPath}`)