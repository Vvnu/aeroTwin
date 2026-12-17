# Work Distribution

Project 1: AeroTwin, a physics-informed neural network (PINN) digital twin of a turbine blade.
Team Lead: V. Reviews and merges into `main` are done by the Team Lead.

| Area | Member | Branch |
|---|---|---|
| Lead, PINN model, integration | V | `vini` |
| Physics, finite difference solver, data | Soujanya | `feature/Intern_Soujanya` |
| Frontend dashboard | Praveen | `Praveen` |

## Week-wise tasks

| Week | V | Soujanya | Praveen |
|---|---|---|---|
| 1 (10 to 14 Dec) | Baseline network, point sampling, training, evaluation, network size experiments | Finite difference solver (2D and 3D), tests, synthetic sensor data, EDA | React app, procedural blade, 3D viewer, wireframe and reset controls |
| 2 (15 to 19 Dec) | DeepXDE PINN, own physics loss, training, physics audit, prediction export | Collocation point generator, hot-wall reference, error maps against the FD field | Colour mapping, mesh export, legend, load predictions, heatmap on the blade |
| 3 (20 to 27 Dec) | Inverse problem: unknown diffusivity learned from sensor data | Sensor loader, noise and outlier handling, recovery tests with a known value | Time slider for a 10 second window, playback, sensor markers on the blade |
| 4 (28 Dec to 4 Jan) | GPU optimisation, mini-batching, benchmarks | FD against PINN accuracy and speed comparison data | Comparison charts, UI polish, deployment |
| Final review (5 to 10 Jan) | Report, demo, viva | Report sections, viva | Slides, demo video, viva |

Mid review: between 20 and 27 Dec. Final review: between 5 and 10 Jan.

## Collaboration process

1. Work on your own branch and commit every day with your own GitHub email.
2. Open a pull request into `main` when a task works.
3. The Team Lead reviews and merges. Authors do not merge their own pull requests.
4. Before merging: `python -m pytest` for Python changes, `npm run build` in `frontend` for dashboard changes.
5. Update the README progress log when the status changes.
6. Answer project messages within 24 hours. After 48 hours of silence, report it to the mentor with screenshots and update this document.