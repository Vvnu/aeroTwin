import Blade3D from './components/Blade3D.jsx'

export default function App() {
  return (
    <div className="app">
      <header className="app-header">
        <h1>AeroTwin</h1>
        <p>Digital twin dashboard for turbine blade heat prediction</p>
      </header>
      <Blade3D />
    </div>
  )
}