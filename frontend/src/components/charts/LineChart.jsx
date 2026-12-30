import { useId, useState } from 'react'

// A small dependency-free SVG chart for one or more series over a numeric x axis.
//
//   series    [{ name, color, mode: 'line' | 'dots', points: [{ x, y }] }]   points sorted by x
//   refLines  [{ y, label }]   dashed horizontal reference lines (a limit, a true value)
//   xFormat / yFormat   number -> text, used on the axes, the tooltip and the table
//
// Hover or the left and right arrow keys move a crosshair that lists every series at that x.
// "Show table" swaps the plot for the same numbers as a table.

const W = 640
const M = { top: 14, right: 78, bottom: 40, left: 54 }
const defaultFormat = (v) => String(Number(v.toPrecision(4)))

function niceTicks(lo, hi, count = 5) {
  if (!(hi > lo)) return [lo]
  const raw = (hi - lo) / count
  const mag = 10 ** Math.floor(Math.log10(raw))
  const step = ([1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= raw) ?? 10 * mag)
  const ticks = []
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) {
    ticks.push(Number(v.toPrecision(12)))
  }
  return ticks
}

function nearest(points, x) {
  let best = points[0]
  for (const p of points) if (Math.abs(p.x - x) < Math.abs(best.x - x)) best = p
  return best
}

export default function LineChart({
  title,
  series,
  xLabel,
  yLabel,
  refLines = [],
  xFormat = defaultFormat,
  yFormat = defaultFormat,
  height = 230,
  yDomain,
}) {
  const id = useId()
  const [hover, setHover] = useState(null) // index into the first series
  const [table, setTable] = useState(false)

  const live = series.filter((s) => s.points.length > 0)
  const first = live[0]?.points ?? []

  const geo = (() => {
    if (live.length === 0) return null
    const xs = live.flatMap((s) => s.points.map((p) => p.x))
    const ys = [...live.flatMap((s) => s.points.map((p) => p.y)), ...refLines.map((r) => r.y)]
    const [x0, x1] = [Math.min(...xs), Math.max(...xs)]
    let [y0, y1] = yDomain ?? [Math.min(...ys), Math.max(...ys)]
    if (!yDomain) {
      const pad = (y1 - y0 || Math.abs(y1) || 1) * 0.08
      y0 -= pad
      y1 += pad
    }
    const innerW = W - M.left - M.right
    const innerH = height - M.top - M.bottom
    const sx = (x) => M.left + (x1 > x0 ? ((x - x0) / (x1 - x0)) * innerW : innerW / 2)
    const sy = (y) => M.top + innerH - ((y - y0) / (y1 - y0 || 1)) * innerH
    return { x0, x1, y0, y1, sx, sy, xt: niceTicks(x0, x1, 5), yt: niceTicks(y0, y1, 4), innerW, innerH }
  })()

  if (!geo) return <div className="viz-empty">No data to plot.</div>
  const { sx, sy } = geo
  const at = hover === null ? null : first[Math.min(hover, first.length - 1)]

  function onMove(e) {
    const box = e.currentTarget.getBoundingClientRect()
    const px = ((e.clientX - box.left) / box.width) * W
    let best = 0
    first.forEach((p, i) => {
      if (Math.abs(sx(p.x) - px) < Math.abs(sx(first[best].x) - px)) best = i
    })
    setHover(best)
  }

  function onKey(e) {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return
    e.preventDefault()
    const step = e.key === 'ArrowRight' ? 1 : -1
    setHover((h) => Math.max(0, Math.min(first.length - 1, (h ?? (step > 0 ? -1 : first.length)) + step)))
  }

  const flip = at && sx(at.x) > W * 0.6

  return (
    <figure className="viz">
      <div className="viz-head">
        {title && <figcaption>{title}</figcaption>}
        {live.length >= 2 && (
          <ul className="viz-legend">
            {live.map((s) => (
              <li key={s.name}>
                <span className={`viz-key viz-key-${s.mode === 'dots' ? 'dot' : 'line'}`} style={{ '--c': s.color }} />
                {s.name}
              </li>
            ))}
          </ul>
        )}
        <button type="button" className="viz-link" onClick={() => setTable((t) => !t)}>
          {table ? 'Show chart' : 'Show table'}
        </button>
      </div>

      {table ? (
        <div className="viz-table-wrap">
          <table className="viz-table">
            <thead>
              <tr>
                <th>{xLabel}</th>
                {live.map((s) => (
                  <th key={s.name}>{s.name}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {first.map((p) => (
                <tr key={p.x}>
                  <td>{xFormat(p.x)}</td>
                  {live.map((s) => (
                    <td key={s.name}>{yFormat(nearest(s.points, p.x).y)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="viz-plot" tabIndex={0} onKeyDown={onKey} onBlur={() => setHover(null)} aria-describedby={id}>
          <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={title ?? 'chart'}>
            {geo.yt.map((v) => (
              <g key={`y${v}`}>
                <line className="viz-grid" x1={M.left} x2={W - M.right} y1={sy(v)} y2={sy(v)} />
                <text className="viz-tick" x={M.left - 8} y={sy(v)} textAnchor="end" dominantBaseline="middle">
                  {yFormat(v)}
                </text>
              </g>
            ))}
            {geo.xt.map((v) => (
              <text key={`x${v}`} className="viz-tick" x={sx(v)} y={height - M.bottom + 16} textAnchor="middle">
                {xFormat(v)}
              </text>
            ))}
            <line className="viz-axis" x1={M.left} x2={W - M.right} y1={height - M.bottom} y2={height - M.bottom} />
            <text className="viz-axis-title" x={M.left + geo.innerW / 2} y={height - 4} textAnchor="middle">
              {xLabel}
            </text>
            <text className="viz-axis-title" transform={`translate(12 ${M.top + geo.innerH / 2}) rotate(-90)`} textAnchor="middle">
              {yLabel}
            </text>

            {refLines.map((r) => (
              <g key={r.label}>
                <line className="viz-ref" x1={M.left} x2={W - M.right} y1={sy(r.y)} y2={sy(r.y)} />
                <text className="viz-ref-label" x={W - M.right + 6} y={sy(r.y)} dominantBaseline="middle">
                  {r.label}
                </text>
              </g>
            ))}

            {at && <line className="viz-cross" x1={sx(at.x)} x2={sx(at.x)} y1={M.top} y2={height - M.bottom} />}

            {live.map((s) => {
              const last = s.points[s.points.length - 1]
              return s.mode === 'dots' ? (
                <g key={s.name}>
                  {s.points.map((p) => (
                    <circle key={p.x} className="viz-dot" cx={sx(p.x)} cy={sy(p.y)} r="3.5" style={{ fill: s.color }} />
                  ))}
                </g>
              ) : (
                <g key={s.name}>
                  <path
                    className="viz-line"
                    d={s.points.map((p, i) => `${i ? 'L' : 'M'}${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`).join('')}
                    style={{ stroke: s.color }}
                  />
                  <circle className="viz-dot" cx={sx(last.x)} cy={sy(last.y)} r="4" style={{ fill: s.color }} />
                </g>
              )
            })}

            {at &&
              live.map((s) => {
                const p = nearest(s.points, at.x)
                return <circle key={s.name} className="viz-dot viz-dot-hover" cx={sx(p.x)} cy={sy(p.y)} r="5" style={{ fill: s.color }} />
              })}

            <rect x={M.left} y={M.top} width={geo.innerW} height={geo.innerH} fill="transparent" onPointerMove={onMove} onPointerLeave={() => setHover(null)} />
          </svg>

          {at && (
            <div
              className="viz-tip"
              style={{ left: `${(sx(at.x) / W) * 100}%`, transform: flip ? 'translateX(calc(-100% - 12px))' : 'translateX(12px)' }}
            >
              <div className="viz-tip-x">
                {xLabel}: {xFormat(at.x)}
              </div>
              {live.map((s) => (
                <div key={s.name} className="viz-tip-row">
                  <span className={`viz-key viz-key-${s.mode === 'dots' ? 'dot' : 'line'}`} style={{ '--c': s.color }} />
                  <strong>{yFormat(nearest(s.points, at.x).y)}</strong>
                  <span>{s.name}</span>
                </div>
              ))}
            </div>
          )}
          <p id={id} className="viz-hint">
            Hover the chart, or focus it and use the left and right arrow keys.
          </p>
        </div>
      )}
    </figure>
  )
}
