# AeroTwin Frontend

React + Three.js dashboard that shows the turbine blade (digital twin viewer).
Later weeks will overlay the PINN temperature predictions on this blade.

## Requirements
- Node.js 20.19 or newer
- npm

## Run steps
```bash
cd frontend
npm install
npm run dev
```
Open the local link printed in the terminal (usually http://localhost:5173).

## Controls
- Drag with the left mouse button: rotate
- Scroll: zoom
- Right mouse drag: pan
- **Wireframe** button: show or hide the mesh triangles
- **Reset view** button: return the camera to the starting position

## Project files
- `src/App.jsx`: page layout and viewer buttons
- `src/components/Blade3D.jsx`: three.js scene, lights and mouse controls
- `src/components/bladeGeometry.js`: blade shape built from code (airfoil, taper, twist, sweep)

## Screenshot
![AeroTwin blade viewer](viewer.png)