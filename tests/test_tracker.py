import numpy as np
import pytest

from football_tracking_interpolation import evaluation
from football_tracking_interpolation.metrica import TrackingData
from football_tracking_interpolation.tracker import (
    InitialLayout,
    Observation,
    log_likelihood,
    predict,
    team_side,
    track,
)

NONE = np.empty((0, 2))


class FailingModel:
    def apply(self, *args, **kwargs):
        raise ValueError("cannot forecast")


FAILING = (FailingModel(), FailingModel())


def test_log_likelihood():
    value = log_likelihood(np.array([1.0, 2.0]), np.zeros(2), np.array([1.0, 2.0]))
    assert value == pytest.approx(-1 - np.log(4))


def test_team_side_ignores_last_player():
    assert team_side(np.array([[50.0, 0], [60.0, 0], [119.0, 0]])) == "low"
    assert team_side(np.array([[61.0, 0], [63.0, 0], [0.0, 0]])) == "high"


def history():
    positions = np.arange(5 * 22 * 2, dtype=float).reshape(5, 22, 2)
    last_seen = np.full((5, 22), -10.0)
    last_seen[:, 0] = [0, 1, 2, 2, 2]  # last sighting at row 2
    last_seen[:, 1] = [0, 1, 2, 3, 4]  # seen in the latest row
    return positions, last_seen


def test_predict_fallback():
    positions, last_seen = history()
    outputs = predict(positions, last_seen, 5, np.zeros((5, 2)), FAILING)
    assert outputs.shape == (20, 2, 2)
    np.testing.assert_array_equal(outputs[:3, :, 0], positions[4, :3])
    np.testing.assert_array_equal(outputs[:3, 0, 1], [(5 - 2) * 4, (5 - 4) * 4, 5 * 4])


def test_predict_single_row_of_history():
    positions, last_seen = history()
    outputs = predict(positions, last_seen, 1, np.zeros((5, 2)), FAILING)
    np.testing.assert_array_equal(outputs[:, :, 0], positions[0, :20])
    assert np.all(outputs[:, :, 1] == (1 + 1) * 4)


def test_predict_mutates_last_seen_in_place():
    positions, last_seen = history()
    predict(positions, last_seen, 4, np.zeros((5, 2)), FAILING)
    assert np.all(last_seen[:4, 2:20] == 0)
    assert np.all(last_seen[4, 2:20] == -10)  # not part of the history
    assert np.all(last_seen[:, 20:] == -10)  # keepers untouched


def test_predict_only_mutates_last_hundred_rows():
    last_seen = np.full((150, 22), -10.0)
    predict(np.zeros((150, 22, 2)), last_seen, 130, np.zeros((150, 2)), FAILING)
    assert np.all(last_seen[:30] == -10)
    assert np.all(last_seen[30:130, :20] == 0)


def first_frame(opponents, layout=None, keeper=NONE):
    team = np.array([[80.0, 10.0], [90.0, 20.0], [10.0, 30.0]])
    observation = Observation(team, keeper, opponents, NONE, np.zeros((0, 2)), 0.0)
    return track([observation], np.zeros((1, 2)), FAILING, layout or InitialLayout())


OPPONENTS = np.array([[20.0, 10.0], [30.0, 20.0], [40.0, 30.0]])


def test_default_layout():
    tracks = first_frame(OPPONENTS)
    positions, ys = tracks.positions[0], np.linspace(0, 80, 10)
    np.testing.assert_array_equal(positions[3:10], np.c_[np.full(7, 90), ys[2:9]])
    np.testing.assert_array_equal(positions[13:20], np.c_[np.full(7, 30), ys[2:9]])
    np.testing.assert_array_equal(positions[20:], [[110, 40], [10, 40]])
    np.testing.assert_array_equal(tracks.last_seen[0, :4], [0, 0, 0, -10])
    np.testing.assert_array_equal(tracks.visible[0, :4], [1, 1, 1, 0])


def test_metrica_layouts():
    first_half = first_frame(OPPONENTS, InitialLayout(True, False, True))
    second_half = first_frame(OPPONENTS, InitialLayout(True, True, True))
    ys = np.linspace(0, 80, 10)
    np.testing.assert_array_equal(first_half.positions[0, 2:10, 0], 90)
    np.testing.assert_array_equal(first_half.positions[0, 2:10, 1], ys[1:9])
    np.testing.assert_array_equal(second_half.positions[0, 2:10, 0], 30)
    np.testing.assert_array_equal(second_half.positions[0, 12:20, 0], 90)
    for tracks in (first_half, second_half):
        np.testing.assert_array_equal(tracks.positions[0, 20:], [[10, 40], [110, 40]])
        # the overwritten player is still flagged as visible
        assert tracks.visible[0, 2] == 1
        assert tracks.last_seen[0, 2] == -10


def test_no_opponents_reuses_reference_count():
    tracks = first_frame(NONE)
    np.testing.assert_array_equal(tracks.positions[0, 13:20, 1], np.linspace(0, 80, 10)[2:9])
    assert np.all(tracks.visible[0, 10:20] == 0)


def test_visible_keeper():
    tracks = first_frame(OPPONENTS, keeper=np.array([[5.0, 41.0]]))
    np.testing.assert_array_equal(tracks.positions[0, 20], [5, 41])
    assert tracks.visible[0, 20] == 1


def test_empty_reference_team():
    observation = Observation(NONE, NONE, OPPONENTS, NONE, NONE, 0.0)
    with pytest.raises(ValueError):
        track([observation], np.zeros((1, 2)), FAILING)


@pytest.mark.parametrize(("half", "minimum"), ((1, 0), (2, 3)))
def test_track_half_settings(half, minimum, monkeypatch):
    captured = {}

    def fake_track(observations, ball, models, **kwargs):
        captured.update(kwargs)
        return track(observations[:1], ball, models, kwargs["layout"])

    monkeypatch.setattr(evaluation, "track", fake_track)
    outfield = np.tile([50.0, 40.0], (100, 10))
    data = TrackingData(outfield, outfield[:, :2], outfield, outfield[:, :2], outfield[:, :2])
    evaluation.track_half(data, half, FAILING)
    assert captured["min_unique_ball_values"] == minimum
    assert captured["layout"] == InitialLayout(True, half == 2, True)
