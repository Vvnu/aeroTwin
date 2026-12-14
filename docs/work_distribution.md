# Work Distribution

AeroTwin is developed on separate member branches and merged into `main` after review.

| Area                    | Member   | Branch                    | Responsibilities                                                                     |
| ----------------------- | -------- | ------------------------- | ------------------------------------------------------------------------------------ |
| Lead / PINN model       | V        | `vini`                    | Neural network, sampling, training, evaluation, experiments, integration and reviews |
| Physics and sensor data | Soujanya | `feature/Intern_Soujanya` | Finite difference solver, numerical validation, sensor data and reference fields     |
| Frontend dashboard      | Praveen  | `Praveen`                 | React and Vite dashboard, blade geometry, Three.js viewer and UI                     |

## Collaboration process

1. Create work on the assigned branch.
2. Commit and push changes every working day.
3. Open a pull request into `main`.
4. Ask the lead and, where relevant, other members to review it.
5. Merge only after tests or build checks pass.

## Week 1 scope

- V: baseline PINN, sampling, training, evaluation and model experiments
- Soujanya: heat equation solver, exact-solution tests and synthetic sensor data
- Praveen: React dashboard, procedural blade geometry and 3D viewer

## Shared integration checks

Before merging a pull request:

- Run `python -m pytest` for Python changes.
- Run `npm run build` in `frontend` for dashboard changes.
- Review generated data, plots and documentation for accidental output files.
- Update the relevant README or progress documentation when the project status changes.
