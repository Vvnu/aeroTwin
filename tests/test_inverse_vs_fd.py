"""Tests for the PINN runner (ml/inverse_pinn_study.py) and the comparison table and figures (ml/inverse_vs_fd.py)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ml import inverse_pinn_study as P
from ml import inverse_vs_fd as C

TINY = dict(steps=30, width=8, depth=2, points=64)


# ------------------------------------------------------------------ the PINN runner
def test_pinn_case_returns_an_error_computed_from_the_estimate():
    r = P.run_pinn_case(0.05, 2, 5, 1.0, **TINY)
    assert r["alpha"] > 0 and r["alpha_true"] == 0.05
    assert r["error_percent"] == pytest.approx(100 * (r["alpha"] / 0.05 - 1))
    assert r["readings"] == 105 and r["sensors"] == 5 and r["seconds"] > 0
    assert (r["width"], r["depth"], r["steps"], r["points"]) == (8, 2, 30, 64)


def test_pinn_case_records_the_alpha_history_and_is_repeatable():
    a = P.run_pinn_case(0.05, 0, 5, 1.0, **TINY)
    b = P.run_pinn_case(0.05, 0, 5, 1.0, **TINY)
    steps = [s for s, _ in a["history"]]
    assert steps[0] == 1 and steps[-1] == 30 and steps == sorted(steps)
    assert all(al > 0 for _, al in a["history"])
    assert a["alpha"] == pytest.approx(b["alpha"], rel=1e-5)
    # the history holds alpha as used in the last step, before that step's update, so it is one step behind
    assert a["history"][-1][1] == pytest.approx(a["alpha"], rel=1e-3)


def test_pinn_case_uses_the_requested_number_of_sensors():
    for n, rows in ((20, 420), (10, 210), (5, 105)):
        assert P.run_pinn_case(0.05, 0, n, 1.0, **TINY)["readings"] == rows


def test_pinn_command_line_saves_json(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert P.main(["--alpha", "0.05", "--sensors", "5", "--noise", "0", "2", "--weights", "1", "--steps", "20",
                   "--width", "8", "--depth", "2", "--points", "64", "--out", str(out)]) == 0
    rows = json.loads(out.read_text())
    assert [(r["sensors"], r["noise_percent"]) for r in rows] == [(5, 0), (5, 2)]
    assert "saved" in capsys.readouterr().out


# ------------------------------------------------------------------ table and figures
def fd_row(s, n, err=0.2, sec=7.0):
    return {"sensors": s, "noise_percent": n, "error_percent": err, "seconds": sec, "alpha": 0.05 * (1 + err / 100)}


def pinn_row(s, n, w, err, width=32, sec=20.0, steps=100):
    return {"sensors": s, "noise_percent": n, "data_weight": w, "error_percent": err, "seconds": sec, "width": width,
            "alpha": 0.05 * (1 + err / 100),
            "steps": steps, "history": [(1, 0.02), (steps // 2, 0.04), (steps, 0.05 * (1 + err / 100))]}


@pytest.fixture
def rows():
    fd = [fd_row(s, n) for s, n in C.CASES]
    small = [pinn_row(s, n, w, -10.0 if w == 1 else -7.0) for s, n in C.CASES for w in (1.0, 10.0)]
    big = [pinn_row(20, 2, 1.0, -3.0, width=64, sec=159.0), pinn_row(5, 5, 10.0, -8.5, width=64, sec=184.0)]
    return fd, small + big


def test_big_and_small_pinn_rows_are_told_apart(rows):
    _, pinn = rows
    assert [C.is_big(r) for r in pinn].count(True) == 2


def test_table_has_a_row_per_case_and_a_dash_where_nothing_was_run(rows):
    fd, pinn = rows
    lines = C.comparison_table(fd, pinn).splitlines()
    assert len(lines) == 2 + 9 and lines[0].startswith("| Sensors | Noise | FD fit |")
    first = lines[2]
    assert first.startswith("| 20 | 0% | 0.0501 (+0.2%, 7 s) | 0.0450 (-10.0%, 20 s) | 0.0465 (-7.0%, 20 s) | - | - |")
    row_20_2 = next(l for l in lines if l.startswith("| 20 | 2% |"))
    assert "0.0485 (-3.0%, 159 s)" in row_20_2 and row_20_2.rstrip().endswith("- |")
    assert "0.0458 (-8.5%, 184 s)" in next(l for l in lines if l.startswith("| 5 | 5% |"))


def test_pick_matches_extra_fields(rows):
    _, pinn = rows
    assert C.pick(pinn, 5, 0, data_weight=10.0)["error_percent"] == -7.0
    assert C.pick(pinn, 5, 0, data_weight=3.0) is None


def test_error_figure_is_written_with_and_without_large_runs(rows, tmp_path):
    fd, pinn = rows
    a = C.plot_errors(fd, pinn, tmp_path / "a.png", 0.05)
    b = C.plot_errors(fd, [r for r in pinn if not C.is_big(r)], tmp_path / "b.png", 0.05)
    assert a.stat().st_size > 5000 and b.stat().st_size > 5000


def test_time_figure_is_written(rows, tmp_path):
    _, pinn = rows
    trace = {"history": [(i, 0.02 + 0.003 * i) for i in range(1, 11)], "seconds": 7.0}
    runs = [(pinn[0], C.SMALL1_COLOR, "PINN small"), (pinn[-2], C.BIG_COLOR, "PINN large")]
    assert C.plot_time(trace, runs, tmp_path / "t.png", 0.05, "20 sensors, 2% noise").stat().st_size > 5000


def test_command_line_writes_both_figures(rows, tmp_path, monkeypatch, capsys):
    from ml import inverse_fd, inverse_fd_study

    fd, pinn = rows
    (tmp_path / "fd.json").write_text(json.dumps(fd))
    (tmp_path / "p.json").write_text(json.dumps(pinn))
    monkeypatch.setattr(inverse_fd, "fit_alpha", lambda *a, **k: SimpleNamespace(
        history=[(i, 0.02 + 0.003 * i) for i in range(1, 11)], seconds=5.0))
    monkeypatch.setattr(inverse_fd_study, "case_data", lambda *a, **k: None)
    assert C.main(["--fd", str(tmp_path / "fd.json"), "--pinn", str(tmp_path / "p.json"),
                   "--out-dir", str(tmp_path / "docs")]) == 0
    assert (tmp_path / "docs" / "inverse_vs_fd_errors.png").exists()
    assert (tmp_path / "docs" / "inverse_vs_fd_time.png").exists()
    assert "| Sensors | Noise |" in capsys.readouterr().out
