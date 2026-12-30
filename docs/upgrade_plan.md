# Upgrade plan (written 29 Dec 2026)

Made after re-reading the three documents: the project brief (`PROJECT.pdf`, Project 1), the internship handbook
(SOP v1.1) and the assignment letter. Each requirement below is quoted or paraphrased from them. "Status" is what
is in the repo on `main` today.

## 1. What the documents ask for

**Project brief (Project 1, AeroTwin)**

| # | Requirement | Status |
|---|---|---|
| B1 | 3D heat equation, PyTorch network T(x, y, z, t) (Week 1) | Done |
| B2 | DeepXDE integrated, physics loss with autograd (Week 2) | Done (own loss is the main model, DeepXDE is the cross-check) |
| B3 | Script that generates thousands of collocation points (Week 2) | Done (`ml/collocation.py`) |
| B4 | Physics Audit: prove the predictions obey the heat equation where no data was given (mid review) | Done (audit and hole test). One check, the maximum principle, still fails slightly |
| B5 | Rendering check: smooth, accurate heatmap on the mesh (mid review) | Done |
| B6 | "Trains on a tiny dataset of real sensor readings" plus the physics | Not done: the forward model trains on physics only. Sensors are used only in the inverse problem |
| B7 | Inverse discovery from (mock) sensor data (Week 3). The brief says "mock" | Done |
| B8 | Time slider over a 10 second window (Week 3) | Done (play and pause on Praveen's branch) |
| B9 | Navier-Stokes and thermodynamic PDEs, conservation of mass, momentum and energy | Not done: heat conduction only, no conservation check |
| B10 | Data ingestion and meshing: turn 3D CAD models of turbine blades into spatial grids | Not done: the blade is generated in code, no CAD file is read |
| B11 | Overlay predictions on the CAD geometry | Partly: a generated blade, scaled into the unit cube |
| B12 | GPU optimisation, millions of collocation points (Week 4) | Not started |
| B13 | Charts comparing PINN inference speed with traditional CFD benchmarks (Week 4) | Not started |
| B14 | "A production-grade Digital Twin visualization environment" (final) | Not met: the dashboard is one page with a blade, slider and legend |

**Handbook (what is scored)**

- Mid review, 35 marks: project implementation 20, viva 5, attendance 5, social media video 5. The implementation
  list is: Week 1 and 2 tasks, **frontend, backend/API, database integration**, functionality, individual
  contribution, architecture understanding.
- Final review, 35 marks, with: all requirements, **frontend and backend integration, database, API
  functionality**, advanced features, code quality, **deployment and a working demonstration**, viva.
- Review weights: implementation 40%, commit discipline 30%, code quality and documentation 20%, teamwork 10%.
- The Work Distribution Document is due before the mid review. The lead merges branches.
- Commits: mid review 10 different days in the last 14, final review every day for 20 days. The handbook itself is
  inconsistent (section 10 and section 8 describe the rule for the team repository, section 3 for each
  member), so ask the mentor which reading is used. Until answered, each member commits every day.

**Assignment letter**

- Scope: collect and preprocess datasets, run EDA, design and evaluate models, document, use version control, send
  progress updates.
- Deliverables: source code, project documentation, **project report, presentation (PPT)**, model evaluation
  results, final demonstration.
- Assessed on: technical competency, quality of deliverables, innovation and problem solving, communication,
  documentation, the final review and presentation.

## 2. About the dataset

No document names a dataset. The wording is: "a tiny dataset of real sensor readings" (brief, use case), "inject
mock sensor data" (brief, Week 3) and "collecting and preprocessing relevant datasets, EDA" (letter).

What we have: 420 synthetic readings from 20 sensors made from the exact solution with noise, per-sensor bias,
drift, 6 spikes and 7 dropouts (`data/generate_sensor_data.py`), cleaned to 407, an EDA notebook, 9 hidden-alpha
sets, and two finite difference reference fields. The inverse problem uses it; the forward model does not.

What is weak: the data is synthetic and made from the same equation, so results on it are the easy case, and the
forward model never sees any data. "Mock" is allowed for the inverse problem, so the synthetic file is defensible
there. Plan: (a) ask the mentor whether a real or provided dataset is expected, (b) add a hybrid forward run that
uses a few sensors plus the physics (item V2 below), (c) write a data card.

## 3. Priorities, from most marks to least

1. Backend/API and database (scored in both reviews). **Built 29 Dec** (`backend/`, 31 tests); the dashboard must use it.
2. Dashboard upgrade (frontend is scored, and the brief asks for a production-grade environment).
3. Deliverables: project report, PPT, evaluation results, demo and the social media video.
4. Week 4 science: GPU, speed comparison with CFD, conservation check.
5. CAD ingestion, hybrid training with data, real data if the mentor supplies it.
6. Deployment and demonstration (final review).

## 4. Task split

**V (lead, ML and backend)**

| ID | Task | Output |
|---|---|---|
| V1 | Backend and database (done 29 Dec) | `backend/`, `tests/test_backend.py` |
| V2 | Hybrid forward training: physics plus N sensor readings with known alpha; study 0, 5, 20 sensors and fewer collocation points | `ml/train_pinn.py --sensors N`, results table |
| V3 | Energy conservation check in the audit: total heat in the cube against the heat that left through the faces | check 7 in `ml/audit.py`, test, doc |
| V4 | Benchmark script: training step and inference time on CPU and GPU, 1e4 to 1e6 points, against the finite difference solver | `ml/benchmark.py`, `outputs/benchmark.json` |
| V5 | Project report, PPT, evaluation results document | `docs/report.md`, deck |
| V6 | Merge PRs daily, keep README and viva notes current | |
| V7 | Analytics panels for the dashboard (done 29 Dec): `api.js`, `LineChart`, `AlphaPanel`, `AuditPanel`, `SensorChart`, `AnalyticsPanels` | `frontend/src/components/` |

**Soujanya (numerics and data)**

| ID | Task | Output |
|---|---|---|
| S1 | Mesh ingestion: read an STL or OBJ blade file, scale it into the unit cube, write `mesh_vertices.json`, sample points inside it | `ml/mesh_io.py`, test, sample blade file with its licence noted |
| S2 | Finite difference timing for several grid sizes, for the PINN-versus-CFD chart | `data/fd_timing.json` |
| S3 | Re-run `docs/pinn_vs_fd.md` with the 6000-step model (now 0.0531 against 0.0299) | updated report |
| S4 | Finite difference least-squares baseline for alpha, to compare with the PINN | `docs/inverse_results.md` section |
| S5 | Data card: what each file is, how it was made, limits | `docs/dataset.md`, EDA figures |

**Praveen (dashboard)**

| ID | Task | API call |
|---|---|---|
| P1 | Read frames from the API, keep `predictions.json` as the fallback when the API is down | `GET /api/frame?t=` |
| P2 | Source toggle: PINN, exact, finite difference, difference (diverging colours) | `source=` |
| P3 | Stat cards: hottest, coolest, mean, change since start, for the chosen time | from the frame values |
| P4 | Click a sensor marker to choose the sensor: pass `sensorId` and `onSensorChange` to `<AnalyticsPanels />` (the chart itself is V7), or open the page from a link | `GET /api/sensors/{id}/readings` |
| P5 | Done in part: `AlphaPanel.jsx` (compact panel, 29 Dec). Still to do: add a link from the blade page header to `/analytics.html` (the page is V7) and mount `AlphaPanel` where it should show; make `inverse_result.json` appear in `frontend/public/` (the file is written to `outputs/` by `python -m ml.inverse`; `ml/export_inverse.py` named in the panel does not exist yet) | `GET /api/inverse` |
| P6 | Sidebar or tab navigation between Blade, Analytics and later Performance | |
| P7 | Download CSV button | `GET /api/readings.csv` |
| P8 | Model performance page: charts from the benchmark (after V4 and S2) | `GET /api/runs?kind=benchmark` |
| P9 | Layout: sidebar pages, legend title "Temperature (normalised)", fix the two lint warnings | |

## 5. Schedule (commit every day, each member, own branch)

| Date | V | Soujanya | Praveen |
|---|---|---|---|
| Tue 29 Dec | V1 | S3 | P1 |
| Wed 30 Dec | V2 | S2 | P2, P3 |
| Thu 31 Dec | V3 | S1 | P4 |
| Fri 1 Jan | V4 on the GPU laptop | S4 | P5, P6 |
| Sat 2 Jan | V4 results | S5 | P7 |
| Sun 3 Jan | V5 report | check teammates | P8 |
| Mon 4 Jan | PPT, demo recording | S1 finish | P9, polish |
| Tue 5 Jan | freeze, full dry run on a clean clone | | |

The final review is between the 5th and 10th. The exact date is not known yet.

## 6. Ask the mentor (one message)

1. Is a specific or real dataset expected, or is mock sensor data enough?
2. Is a backend and database expected (the handbook scores them)?
3. Is the commit rule per member or for the team repository?
4. What must the social media video show?
5. The review date, and how the missed days 22 to 25 Dec are treated.
6. Is a CAD blade file provided, or may we use a free one?

## 7. Not promised

- Navier-Stokes (airflow) is out of reach in the time left. The energy conservation check covers part of "conservation of energy" only.
- No real turbine data, unless the mentor provides it.
- Speed-up over CFD is a claim only after V4 and S2 have measured it.
