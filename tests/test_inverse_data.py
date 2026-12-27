"""Tests for the hidden-alpha sensor datasets (data/make_inverse_data.py)."""
import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from data import make_inverse_data as M
from ml.sensors import SensorData

DATA_DIR = Path(M.DATA_DIR)
CASES = list(itertools.product(M.ALPHAS, M.NOISE_PERCENTS))


@pytest.fixture(scope="module")
def datasets():
    return {(a, p): M.load_inverse(DATA_DIR / M.file_name(a, p)) for a, p in CASES}


def test_nine_files_exist_with_the_expected_names():
    names = sorted(p.name for p in DATA_DIR.glob("inverse_*.npz"))
    assert names == sorted(M.file_name(a, p) for a, p in CASES)
    assert len(names) == 9


def test_alpha_values_are_not_only_the_project_default():
    assert {0.03, 0.08} <= set(M.ALPHAS)          # the sheet asks for 0.03 and 0.08, not only 0.05
    assert set(M.NOISE_PERCENTS) == {0, 2, 5}


@pytest.mark.parametrize("alpha,pct", CASES)
def test_file_loads_with_the_expected_shape(datasets, alpha, pct):
    ds = datasets[(alpha, pct)]
    d = ds.data
    assert isinstance(d, SensorData)
    assert d.xyzt.shape == (420, 4) and d.T.shape == (420, 1) and d.sensor.shape == (420,)
    assert d.n_sensors == 20
    assert d.xyzt.min() >= 0 and d.xyzt.max() <= 1
    assert np.allclose(np.unique(d.xyzt[:, 3]), np.arange(21) * 0.05)
    assert list(ds.sensor_ids) == [f"S{i:02d}" for i in range(1, 21)]


@pytest.mark.parametrize("alpha,pct", CASES)
def test_alpha_is_stored_and_matches_the_file_name(datasets, alpha, pct):
    ds = datasets[(alpha, pct)]
    assert ds.alpha_true == alpha and ds.noise_percent == pct


@pytest.mark.parametrize("alpha,pct", CASES)
def test_clean_column_is_the_exact_solution_for_the_stored_alpha(datasets, alpha, pct):
    ds = datasets[(alpha, pct)]
    expected = M.exact_solution(ds.data.xyzt, ds.alpha_true)[:, None]
    assert np.allclose(ds.T_clean, expected, atol=1e-12)


@pytest.mark.parametrize("alpha,pct", [c for c in CASES if c[1] > 0])
def test_noise_std_matches_the_setting(datasets, alpha, pct):
    ds = datasets[(alpha, pct)]
    resid = (ds.data.T - ds.T_clean)[:, 0]
    assert ds.noise_std == pytest.approx(pct / 100)
    assert resid.std() == pytest.approx(pct / 100, rel=0.12)   # 420 readings: sample std is good to about 3.5%
    assert abs(resid.mean()) < 3 * (pct / 100) / math.sqrt(len(resid))   # unbiased


@pytest.mark.parametrize("alpha", M.ALPHAS)
def test_zero_noise_file_is_exactly_the_clean_data(datasets, alpha):
    ds = datasets[(alpha, 0)]
    assert np.array_equal(ds.data.T, ds.T_clean) and ds.noise_std == 0.0


def test_files_do_not_share_one_noise_draw(datasets):
    a = (datasets[(0.03, 2)].data.T - datasets[(0.03, 2)].T_clean)[:, 0]
    b = (datasets[(0.05, 2)].data.T - datasets[(0.05, 2)].T_clean)[:, 0]
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.2


def test_faster_diffusion_decays_faster(datasets):
    at_end = {a: datasets[(a, 0)].data.T[datasets[(a, 0)].data.xyzt[:, 3] == 1.0].mean() for a in M.ALPHAS}
    assert at_end[0.03] > at_end[0.05] > at_end[0.08]


def test_every_file_uses_the_same_sensor_positions(datasets):
    first = next(iter(datasets.values())).data.xyzt
    for ds in datasets.values():
        assert np.array_equal(ds.data.xyzt, first)


def test_positions_are_the_project_sensors():
    ids, pos = M.sensor_positions()
    assert len(ids) == 20 and pos.shape == (20, 3)
    assert pos.min() >= 0.1 and pos.max() <= 0.9      # at least 0.1 from every face, as in sensor_data.csv


@pytest.mark.parametrize("alpha,pct", CASES)
def test_committed_files_are_reproduced_by_the_generator(datasets, alpha, pct):
    fresh = M.make_dataset(alpha, pct)
    with np.load(DATA_DIR / M.file_name(alpha, pct), allow_pickle=False) as f:
        assert sorted(f.files) == sorted(fresh)
        for k in fresh:
            if f[k].dtype.kind == "f":      # sin and exp may differ in the last digit between systems
                assert np.allclose(f[k], fresh[k], rtol=0, atol=1e-12), k
            else:
                assert np.array_equal(f[k], fresh[k]), k


def test_make_all_writes_nine_files(tmp_path):
    paths = M.make_all(tmp_path)
    assert len(paths) == 9 and all(p.exists() for p in paths)
    assert M.load_inverse(paths[0]).alpha_true == M.ALPHAS[0]


def test_truth_is_kept_apart_from_the_training_data(datasets):
    ds = datasets[(0.03, 2)]
    for forbidden in ("alpha_true", "T_clean", "alpha"):
        assert not hasattr(ds.data, forbidden)           # the object a model receives has no truth in it
    assert not np.array_equal(ds.data.T, ds.T_clean)     # and the measured column is the noisy one


def test_sensor_subsets_are_nested_and_spread_out(datasets):
    ds = datasets[(0.05, 2)]
    s20 = M.select_sensors(ds.data, 20, ds.sensor_order)
    s10 = M.select_sensors(ds.data, 10, ds.sensor_order)
    s5 = M.select_sensors(ds.data, 5, ds.sensor_order)
    assert (s20.n_sensors, s10.n_sensors, s5.n_sensors) == (20, 10, 5)
    assert len(s20) == 420 and len(s10) == 210 and len(s5) == 105
    assert set(s5.sensor) <= set(s10.sensor) <= set(s20.sensor)

    def min_gap(sub):
        p = np.unique(sub.xyzt[:, :3], axis=0)
        return min(np.linalg.norm(a - b) for a, b in itertools.combinations(p, 2))

    naive5 = ds.data.subset(np.isin(ds.data.sensor, np.arange(5)))      # S01 to S05
    assert min_gap(s5) >= 0.4 > min_gap(naive5)


def test_select_sensors_rejects_bad_counts(datasets):
    ds = datasets[(0.05, 0)]
    for n in (0, 21):
        with pytest.raises(ValueError):
            M.select_sensors(ds.data, n, ds.sensor_order)


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError):
        M.make_dataset(0.0, 2)
    with pytest.raises(ValueError):
        M.make_dataset(-0.05, 2)
    with pytest.raises(ValueError):
        M.make_dataset(0.05, -1)


def test_exact_solution_matches_the_project_formula():
    # same formula as ml.physics.heat.exact_solution, written out here at one point
    x = np.array([[0.3, 0.4, 0.5, 0.25]])
    expected = math.exp(-3 * math.pi**2 * 0.05 * 0.25) * math.sin(math.pi * 0.3) * math.sin(math.pi * 0.4) * math.sin(math.pi * 0.5)
    assert M.exact_solution(x, 0.05)[0] == pytest.approx(expected)
