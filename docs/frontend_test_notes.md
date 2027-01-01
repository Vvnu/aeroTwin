# Frontend Test Notes — 31 Dec 2026

Tested on branch `Praveen` after pulling `main` with backend running on `http://127.0.0.1:8000` and Vite on `http://localhost:5173`.

## Blade View (`http://localhost:5173/`)
- [ ] 3D turbine blade renders smoothly with black theme and white fill light
- [ ] 20 sensor markers appear aligned on the blade; show/hide toggle works
- [ ] Time slider, Play/Pause, speed, and loop work across the 10 s window
- [ ] Frames load from `/api/frame` and source toggle works
- [ ] Stat cards and CSV link render and work properly
- [ ] **Info** drawer opens and displays `AlphaPanel` (Recovered alpha)
- [ ] **Analytics** link navigates cleanly to `/analytics.html`

## Analytics View (`http://localhost:5173/analytics.html`)
- [ ] **Inverse problem: finding alpha** chart and table load (`0.0461` vs `0.0500`)
- [ ] **Physics audit** displays `4 of 6 checks pass`
- [ ] **Sensors: measured against the model** updates when switching sensor dropdown

## Bugs & Layout Issues Found
1. *(Add any narrow-viewport overlap or floating pill issues found)*
2. *(Add any missing-file or stopped-backend error state issues found)*
3. *(Add screenshot paths or notes for any visual glitches found)*
