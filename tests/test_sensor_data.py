import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.generate_sensor_data import CONFIG, clean, generate, reference_field, truth  # noqa: E402


def test_generation_is_reproducible():
    a, _ = generate()
    b, _ = generate()
    assert a.equals(b)


def test_shape_and_ranges():
    df, _ = generate()
    assert len(df) == CONFIG["n_sensors"] * 21
    for col in ("x", "y", "z"):
        assert df[col].between(CONFIG["sensor_margin"], 1 - CONFIG["sensor_margin"]).all()
    assert df.t.min() == 0.0 and np.isclose(df.t.max(), CONFIG["t_end"])
    assert df.T_measured.isna().any()  # dropouts were injected


def test_true_column_is_exact_solution():
    df, _ = generate()
    expected = truth(df.x, df.y, df.z, df.t)
    assert np.allclose(df.T_true, expected)


def test_noise_level_matches_config():
    df, _ = generate()
    d = df.dropna(subset=["T_measured"])
    d = d[~d.is_outlier]
    resid = d.T_measured - d.T_true
    # noise + bias + drift: slightly above the configured noise std, well below 2x
    assert CONFIG["noise_std"] * 0.8 < resid.std() < CONFIG["noise_std"] * 2


def test_reference_field_matches_exact():
    _, err = reference_field()
    assert err < 2e-3


def test_clean_data_has_no_dropouts_or_outliers():
    df, _ = generate()
    c = clean(df)
    assert not c.T_measured.isna().any()
    assert len(c) == len(df) - df.T_measured.isna().sum() - df.is_outlier.sum()
    assert list(c.columns) == ["x", "y", "z", "t", "T_measured"]


def test_committed_clean_file_matches_generator():
    import pandas as pd

    df, _ = generate()
    saved = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "sensor_data_clean.csv")
    assert len(saved) == len(clean(df))
    assert np.allclose(saved.T_measured.values, clean(df).T_measured.values, atol=1e-6)