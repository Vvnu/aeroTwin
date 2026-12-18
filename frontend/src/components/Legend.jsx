import { valueToColor } from './colorMap'

// Same colours as the blade, sampled into a CSS gradient (hot at the top)
const GRADIENT = `linear-gradient(to top, ${Array.from({ length: 11 }, (_, i) =>
  valueToColor(i / 10).getStyle(),
).join(', ')})`

const format = (v) => (Number.isFinite(v) ? v.toFixed(Math.abs(v) >= 100 ? 0 : 2) : '-')

export default function Legend({ min, max, label = 'Temperature' }) {
  return (
    <div className="legend">
      <div className="legend-title">{label}</div>
      <div className="legend-body">
        <div className="legend-bar" style={{ background: GRADIENT }} />
        <div className="legend-labels">
          <span>{format(max)}</span>
          <span>{format(min)}</span>
        </div>
      </div>
    </div>
  )
}