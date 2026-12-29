import numpy as np
import pytest

from football_tracking_interpolation.tracker import (
    Observation,
    initial_sides,
    log_likelihood,
    predict,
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


def view(team, opponents, keeper=NONE):
    return Observation(team, keeper, opponents, NONE, NONE, 0.0)


def test_initial_sides():
    low, high = np.array([[30.0, 0], [40.0, 0]]), np.array([[70.0, 0], [90.0, 0]])
    assert initial_sides(view(low, high)) == ("low", "high")
    assert initial_sides(view(high, low)) == ("high", "low")
    assert initial_sides(view(NONE, high)) == ("low", "high")
    assert initial_sides(view(high, NONE)) == ("high", "low")
    assert initial_sides(view(NONE, NONE)) == ("low", "high")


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


TEAM = np.array([[80.0, 10.0], [90.0, 20.0], [70.0, 30.0]])
OPPONENTS = np.array([[20.0, 10.0], [30.0, 20.0]])


def test_first_frame():
    tracks = track([view(TEAM, OPPONENTS)], np.zeros((1, 2)), FAILING)
    positions = tracks.positions[0]
    np.testing.assert_array_equal(positions[:3], TEAM)
    np.testing.assert_array_equal(positions[3:10], np.c_[np.full(7, 90), np.arange(10, 80, 10)])
    np.testing.assert_array_equal(positions[10:12], OPPONENTS)
    np.testing.assert_array_equal(positions[12:20, 0], 30)
    np.testing.assert_allclose(positions[12:20, 1], np.arange(1, 9) * 80 / 9)
    np.testing.assert_array_equal(positions[20:], [[110, 40], [10, 40]])
    np.testing.assert_array_equal(tracks.last_seen[0, :4], [0, 0, 0, -10])
    np.testing.assert_array_equal(tracks.visible[0].nonzero()[0], [0, 1, 2, 10, 11])


def test_first_frame_known_sides():
    tracks = track([view(TEAM, NONE)], np.zeros((1, 2)), FAILING, sides=("low", "high"))
    np.testing.assert_array_equal(tracks.positions[0, 3:10, 0], 30)
    np.testing.assert_array_equal(tracks.positions[0, 10:20, 0], 90)
    np.testing.assert_array_equal(tracks.positions[0, 20:], [[10, 40], [110, 40]])


def test_first_frame_visible_keeper():
    keeper = np.array([[5.0, 41.0]])
    tracks = track([view(TEAM, OPPONENTS, keeper)], np.zeros((1, 2)), FAILING)
    np.testing.assert_array_equal(tracks.positions[0, 20], [5, 41])
    assert tracks.visible[0, 20] == 1
    assert tracks.last_seen[0, 20] == 0


def test_first_frame_with_too_many_players():
    crowd = np.tile([[40.0, 40.0]], (12, 1))
    tracks = track([view(crowd, OPPONENTS)], np.zeros((1, 2)), FAILING)
    np.testing.assert_array_equal(tracks.positions[0, 10:12], OPPONENTS)
