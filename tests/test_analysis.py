import numpy as np
import pytest
from conftest import ROOT

from football_tracking_interpolation.analysis import load_errors, mean_error, steps_since_visible
from football_tracking_interpolation.evaluation import summarise_errors


def test_steps_since_visible():
    visible = np.array([[0, 0], [0, 0], [1, 0], [0, 0], [0, 0]])
    times = steps_since_visible(visible)
    np.testing.assert_array_equal(times[:, 0], [2, 1, 0, 1, 2])
    np.testing.assert_array_equal(times[:, 1], [300] * 5)


def test_steps_since_visible_cap():
    visible = np.zeros((401, 2))
    visible[0, 0] = 1  # past sightings are not capped
    visible[400, 1] = 1  # future ones are
    times = steps_since_visible(visible)
    assert times[399, 0] == 399
    assert times[0, 1] == 300
    assert times[200, 1] == 200


def test_summarise_errors():
    summary = summarise_errors(np.array([[0.0, 16.0, 144.0]]))
    assert summary.within_5m == 50
    assert summary.within_10m == 50
    assert summary.rmse == pytest.approx(np.sqrt(80))
    assert summary.mae == pytest.approx(8)


def test_load_errors_trims_and_concatenates(tmp_path):
    for half in (1, 2):
        array = np.arange(70 * 20, dtype=float).reshape(70, 20) * half
        np.save(tmp_path / f"{half}H_O_static.npy", array)
    loaded = load_errors(tmp_path, "static", out_of_phase=True)
    assert loaded.shape == (20, 20)
    np.testing.assert_array_equal(loaded[10:], 2 * loaded[:10])
    assert loaded[0, 0] == 600


def test_published_headline_error():
    errors = load_errors(ROOT / "results" / "errors")
    assert mean_error(errors) == pytest.approx(7.3345830457036465, rel=1e-12)
