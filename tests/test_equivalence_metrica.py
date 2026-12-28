"""The package must equal the original Metrica notebook plus the listed fixes, bit for bit."""

import metrica_evaluation as legacy
import numpy as np
import pytest
import synthetic

from football_tracking_interpolation import evaluation
from football_tracking_interpolation.analysis import steps_since_visible
from football_tracking_interpolation.metrica import camera_view, load_game, load_tracking
from football_tracking_interpolation.smoothing import hold_last_position, interpolate_tracks
from football_tracking_interpolation.tracker import predict

HOME, AWAY = synthetic.METRICA_FILES["home"], synthetic.METRICA_FILES["away"]
WEIGHTS = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
pytestmark = pytest.mark.filterwarnings("ignore")


def same(actual, expected, message=""):
    np.testing.assert_array_equal(actual, expected, strict=True, err_msg=message)


@pytest.fixture(scope="module")
def csv_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("metrica")
    synthetic.write_metrica(directory)
    return directory


@pytest.fixture(scope="module", params=(1, 2), ids=("1H", "2H"))
def half(request):
    return request.param


@pytest.fixture(scope="module")
def old(half, csv_dir, legacy_models, tmp_path_factory):
    directory = tmp_path_factory.mktemp(f"old{half}H")
    for name in (HOME, AWAY):
        (directory / name).symlink_to(csv_dir / name)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(directory)
        namespace = legacy.run(half, *legacy_models)
    return namespace, directory


@pytest.fixture(scope="module")
def data(half, csv_dir):
    return load_game(csv_dir / HOME, csv_dir / AWAY, half)


@pytest.fixture(scope="module")
def new(half, data, models, tmp_path_factory):
    """One ``evaluate_half`` run, keeping the tracks it computed."""
    directory = tmp_path_factory.mktemp(f"new{half}H")
    captured = []
    original = evaluation.track_data

    def track_data(*args, **kwargs):
        captured.append(original(*args, **kwargs))
        return captured[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(evaluation, "track_data", track_data)
        evaluation.evaluate_half(data, half, models, directory)
    return captured[0], directory


@pytest.mark.parametrize("name", (HOME, AWAY))
def test_load_tracking(name, half, csv_dir):
    expected = legacy.loader()(csv_dir / name, half)
    for actual, wanted in zip(load_tracking(csv_dir / name, half), expected, strict=True):
        same(actual, wanted)
    assert len(expected[0]) > 25 * 100


def test_camera_view(data, old):
    namespace = old[0]
    for step in range(namespace["dat_num"]):
        expected = namespace["Filter_Positions"](25 * step)
        view = camera_view(data, 25 * step, float(step))
        actual = (view.team, view.team_keeper, view.opponents, view.opponent_keeper, view.ball)
        for got, wanted in zip(actual, expected, strict=True):
            same(got, wanted)


def test_tracks(old, new):
    namespace, tracks = old[0], new[0]
    assert len(tracks.positions) > 100
    same(tracks.positions, namespace["all_positions"])
    same(tracks.last_seen, namespace["all_times"])
    same(tracks.visible, namespace["visible"])
    same(np.repeat(tracks.times[:, None], 22, axis=1), namespace["true_times"])


def test_smoothing(old, new):
    namespace, tracks = old[0], new[0]
    same(interpolate_tracks(tracks), namespace["filtered_positions"])
    same(
        interpolate_tracks(tracks, velocity_weight=0),
        namespace["filtered_positions_no_velocity"],
    )
    same(hold_last_position(tracks), namespace["filtered_positions_static"])
    for weight, expected in zip(WEIGHTS, namespace["processed_positions"], strict=True):
        same(interpolate_tracks(tracks, velocity_weight=weight), expected, f"weight {weight}")


def test_all_error_arrays(half, old, new):
    names = sorted(path.name for path in old[1].glob("*.npy"))
    assert len(names) == 28
    renamed = [name.replace("1H", f"{half}H") for name in names]
    assert sorted(path.name for path in new[1].glob("*.npy")) == renamed
    for name, new_name in zip(names, renamed, strict=True):
        same(np.load(new[1] / new_name), np.load(old[1] / name), name)
    assert np.any(np.load(new[1] / f"{half}H.npy"))


def test_steps_since_visible_matches_notebook(old):
    namespace = dict(old[0])
    legacy.run_cell(namespace, 22)
    same(steps_since_visible(namespace["visible"])[:, :20], namespace["times"][:, :20])


def test_predictions_identical(half, old, models):
    gen = np.random.default_rng(half)
    positions = 40 + np.cumsum(gen.normal(0, 1, (120, 22, 2)), axis=0)
    last_seen = np.repeat(np.arange(120.0)[:, None], 22, axis=1)
    last_seen[-10:] = last_seen[-11]
    ball = 40 + np.cumsum(gen.normal(0, 1, (130, 2)), axis=0)
    expected = old[0]["Predict"](positions, last_seen.copy(), 120, ball)
    same(predict(positions, last_seen.copy(), 120, ball, models), expected)
