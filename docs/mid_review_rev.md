1. The one-sentence idea

"The model runs offline in Python and writes its predictions to a JSON file. The dashboard is a React and Three.js viewer that reads that file and paints it on a 3D blade, with a time slider. It does not run the model in the browser."

2. The data flow (draw this or say it in order)
Train: python -m ml.train_pinn writes outputs/pinn.pt.
Audit: python -m ml.audit checks it against the physics.
Export: python -m ml.export_predictions reads the blade mesh (frontend/public/mesh_vertices.json, 1968 vertices) and writes frontend/public/predictions.json.
Show: the React app loads both JSON files and colours each vertex by temperature at the chosen time.

predictions.json is the contract between the ML side (V) and the UI side (Praveen). Its format is: times, min, max, unit, model, number of vertices, and values (one row per time step, one number per vertex).

3. The dashboard files (frontend/)
File	What it does
public/mesh_vertices.json	The blade geometry: 1968 vertices, scaled to [0, 1]
public/predictions.json	The model's temperatures for 11 time steps (our export)
src/App.jsx	Loads the data, holds the time slider (0 to 10 s) and play/pause
src/components/Blade3D.jsx	The Three.js 3D blade, coloured by temperature, rotatable
src/colorMap.js	Converts a temperature to a colour
src/components/Legend.jsx	The colour bar with the temperature range
src/components/SensorMarkers.jsx	The 20 sensor points shown on the blade, with a hide/show button
public/sensors.json and scripts/exportSensors.mjs	Sensor positions, generated from data/sensor_data.csv
4. The demo, in this order (about 1 minute)
Open the page. Say: "This is the blade, coloured by the model's temperature."
Drag the slider from 0 to 10 s. Say: "The hot centre cools, as the heat equation says."
Rotate the blade to show it is 3D.
Point at the legend: "Dimensionless temperature, from the start shape peaking at 1 down to 0."
Click "Hide sensors (20)" and back. Say: "These are the 20 sensor positions, which the inverse solver uses."

Check one thing before showing: the legend reads "Temperature (dimensionless (start shape peaks at 1))" with double brackets. If it is still there, do not point at that text.

5. The other files in the project (the "what we did")
Folder	Content	Plain explanation
ml/	Model, loss, training, audit, export, inverse, study scripts	The science: all the Python
ml/physics/	heat.py (exact solution), loss.py (loss terms)	The physics we enforce
ml/models/network.py	TemperatureNet	The neural network
ml/config.yaml	Model size, learning rate	Settings in one place
data/	Sensor CSVs, reference fields, hidden-alpha datasets	Inputs for training and checking
tests/	137 tests	Proof the code works
docs/	Audit report, results, viva notes, work distribution	Our written evidence
README.md	Setup, run commands, daily log	Entry point for anyone new
outputs/	Trained models, audit.json, inverse_result.json	Generated results (not hand-written)
6. Who did what in the UI
Praveen: the whole viewer: 3D blade, heatmap colours, legend, slider, sensor markers, play/pause.
V (you): export_predictions, which writes the file the viewer reads, plus the scaling of the time axis shown as 0 to 10 s.
Soujanya: the sensor data that the markers show, and the FD reference we compare against.
7. Questions you may get
Does the model run in the browser? No. It is run in Python and exported. The browser only displays results.
Is it live? Not yet. To update it you re-run the export.
Where does the blade shape come from? A procedural blade mesh. The physics is on the unit cube, and the mesh is scaled into it. Say this openly.
What does the colour mean? Dimensionless temperature. It is not kelvin.
How do you know the heatmap is right? The audit and the comparison with the FD solver check the numbers behind it.