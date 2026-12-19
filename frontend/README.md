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
- **Time dropdown**: choose which time step is drawn on the blade

## Project files
- `src/App.jsx`: page layout and viewer buttons
- `src/components/Blade3D.jsx`: three.js scene, lights and mouse controls
- `src/components/bladeGeometry.js`: blade shape built from code (airfoil, taper, twist, sweep)
- `src/components/colorMap.js`: turns a value into a colour and paints the blade vertices
- `src/components/Legend.jsx`: colour bar with min and max labels
- `scripts/makeDemoPredictions.mjs`: makes `public/predictions_demo.json` (3 demo times)

## Screenshot
![AeroTwin blade viewer](viewer.png)
## Predictions
The viewer loads `public/predictions.json` (written by `ml/export_predictions.py`):
a `times` list and one row of `values` per time, with one number per blade vertex,
in the same order as `public/mesh_vertices.json`. The colour bar shows the minimum
and maximum, and the dropdown picks the time.

Until the real file is added, the viewer falls back to `public/predictions_demo.json`
(3 demo times) and says so on the page. If neither file loads, it shows a message
instead of a heatmap.

## Mesh export
`node scripts/exportMesh.mjs` writes `public/mesh_vertices.json`: 1968 blade
vertices scaled to the unit cube, per axis, in the same order as the viewer's
geometry (so predictions can be matched vertex by vertex).

Scale factors (from the script output):
- min:  [-0.481761, 0, -0.303765]
- size: [1.509176, 6, 0.84736]

To go back to the original blade coordinates: `original = unit * size + min`.