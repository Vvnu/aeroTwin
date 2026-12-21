# Praveen: Week 2 viva answers (dashboard)

## 1. What does the dashboard do?
It is a React app that shows the turbine blade in 3D and colours it with the predicted temperature. The blade is built from code in `bladeGeometry.js`: one airfoil-shaped ring is repeated along the blade, and each ring is scaled (taper), rotated (twist) and shifted (sweep). There are 41 rings of 48 points, so 1968 vertices, joined into triangles. `Blade3D.jsx` draws it with three.js (lights, a floor grid, mouse rotate, zoom and pan), and `App.jsx` loads `predictions.json` and passes the values to it.

## 2. How does a temperature become a colour?
`colorMap.js` takes a value, scales it to 0..1 between the minimum and maximum, clamps it, and blends through five colours: blue, cyan, green, yellow and red. One colour is stored per vertex, and the graphics card blends the colours smoothly across each triangle, which gives the smooth gradient.

## 3. How do predictions line up with the mesh?
`exportMesh.mjs` builds the same blade, scales each axis to 0..1 (the unit cube) and writes the vertices to `mesh_vertices.json`, in the same order as the viewer's geometry. V's `export_predictions.py` reads that file and writes one value per vertex per time, so row position `i` in `predictions.json` is vertex `i` on the blade. The loader rejects any row that does not have exactly 1968 numbers.

## 4. What happens if predictions.json is missing or wrong?
`App.jsx` loads the file with `fetch` and keeps a status: loading, ready or error. Before using the data, `checkPredictions` checks that `times` and `values` are lists, that there is one row per time, and that every row has 1968 numbers. If anything fails, a message appears at the bottom left of the page and the blade shows placeholder colours that are labelled as not real, so the page is never blank. In the dev server a missing file comes back as the HTML page, so I also catch the JSON parse error and show a clear message.

## 5. How does the time dropdown work?
The time slider has one position for each time in the file: 11 positions, shown as 0 to 10 seconds, because the file's scaled time (0 to 1) is mapped onto a 10 second window. Moving it sets an index, and `App.jsx` passes that row of values to `Blade3D`, which updates the colour attribute of the existing mesh in place instead of rebuilding it. The legend uses the file's minimum and maximum for every time, so a colour means the same thing at every time step.

## 6. What does the picture prove, and what doesn't it?
The viewer only shows what the file contains. It cannot tell me whether the physics is right. That is what V's audit checks, on 20,000 fresh points against the exact solution. In my clean-clone run the L2 error was 0.0416 and the PDE residual 0.0190, both inside the targets (0.05 and 0.02). Two checks failed by a small margin: the cold faces (max 0.0569 against 0.05) and the maximum principle (minimum temperature -0.054, below -0.02), so temperatures on the cold faces are not exactly zero and a few values dip slightly below zero. The hole test gave a penalty of 1.11 times, which is close to 1, so the physics loss does fill a box where there were no training points. Until the real file arrived I used demo data, which was fake and labelled as demo on the page.

## 7. Why the unit cube?
The PINN works on a unit cube, with time also running from 0 to 1, so the blade is scaled to fit that cube, separately on each axis. The scale factors are in the frontend README (min [-0.481761, 0, -0.303765], size [1.509176, 6, 0.84736]). To go back to blade coordinates: original = unit x size + min. A limitation is that scaling each axis separately stretches the blade, so the problem solved on the cube is not exactly the physics of the real blade shape. The times in the file are scaled times (0 to 1), not seconds.

## 8. What comes next?
The slider is done. Next come playback (play and pause through the 10 seconds) and sensor markers on the blade, so the sensor readings can be compared with the predicted heat, and then showing the inverse-problem results (the unknown parameters found from sensor data).

## Clean-clone check (20 Dec)
I cloned the repo fresh. In `frontend/`, `npm install` and `npm run build` passed, and the dashboard showed the real predictions with a working time dropdown. In Python I created a virtual environment, installed `requirements.txt` and ran the three audit commands from `docs/physics_audit.md`: they ran and gave an L2 error of 0.0416 and a residual of 0.0190 (both within target), with the cold-faces and maximum-principle checks failing by a small margin, as in V's report. `python -m pytest -q` gave 78 passed, 27 failed and 6 errors. Every failure is an Apple MPS device error (the tests mix CPU and GPU tensors on my M-series Mac), not a wrong result. I did not change any code, and I did not find the cause.
