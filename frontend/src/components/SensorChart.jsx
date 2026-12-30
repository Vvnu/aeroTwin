import { useApi } from '../api'
import LineChart from './charts/LineChart'
import PanelState from './PanelState'

const BLUE = '#338ced' // categorical slot 1
const ORANGE = '#e76624' // categorical slot 2

// One sensor: what it measured against what the model predicts at the same points.
export default function SensorChart({ sensorId }) {
  const { status, data, error, reload } = useApi(sensorId == null ? null : `/api/sensors/${sensorId}/readings`)
  if (sensorId == null) return <div className="panel-state">Choose a sensor.</div>
  if (!data) return <PanelState status={status} error={error} onRetry={reload} />

  const measured = data.seconds.map((x, i) => ({ x, y: data.measured[i] }))
  const model = data.pinn ? data.seconds.map((x, i) => ({ x, y: data.pinn[i] })) : []
  const [px, py, pz] = data.position

  return (
    <LineChart
      title={`Sensor ${data.sensor} at (${px.toFixed(2)}, ${py.toFixed(2)}, ${pz.toFixed(2)})`}
      series={[
        { name: 'Measured', color: ORANGE, mode: 'dots', points: measured },
        { name: 'PINN prediction', color: BLUE, mode: 'line', points: model },
      ]}
      xLabel="Time (s)"
      yLabel="Temperature (normalised)"
      xFormat={(v) => v.toFixed(1)}
      yFormat={(v) => v.toFixed(2)}
    />
  )
}
