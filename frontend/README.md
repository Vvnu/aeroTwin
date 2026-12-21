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
The time slider has one position for each time in the file: 11 positions, shown as 0 to 10 seconds, because the file's scaled time (0 to 1) is mapped onto a 10 second window. Moving it sets an index, and `App.jsx` passes that row of values to `Blade3D`, which updates the colour attribute of the existing mesh in place instead of rebuilding it. The legend uses the file's minimum and maximum for every time, so a colour means the same thing at every time step.

## Screenshot
![AeroTwin blade viewer](viewer.png)
## Predictions
The viewer loads `public/predictions.json` (written by `ml/export_predictions.py`):
a `times` list and one row of `values` per time, with one number per blade vertex,
in the same order as `public/mesh_vertices.json`. The colour bar shows the minimum
and maximum, and the dropdown picks the time.

If the file is missing or has the wrong shape, the page shows a message instead of a heatmap.

## Mesh export
`node scripts/exportMesh.mjs` writes `public/mesh_vertices.json`: 1968 blade
vertices scaled to the unit cube, per axis, in the same order as the viewer's
geometry (so predictions can be matched vertex by vertex).

Scale factors (from the script output):
- min:  [-0.481761, 0, -0.303765]
- size: [1.509176, 6, 0.84736]

To go back to the original blade coordinates: `original = unit * size + min`.
