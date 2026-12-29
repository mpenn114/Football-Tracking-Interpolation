import numpy as np

from football_tracking_interpolation.smoothing import (
    hold_last_position,
    interpolate_tracks,
    mean_velocities,
)
from football_tracking_interpolation.tracker import Tracks


def make_tracks():
    """Players 0 and 20 are seen in rows 0 and 4; player 1 moves 1 m per row."""
    positions = np.zeros((5, 22, 2))
    last_seen = np.zeros((5, 22))
    visible = np.zeros((5, 22))
    for player in (0, 20):
        positions[4, player] = [10, 4]
        last_seen[4, player] = 4
        visible[[0, 4], player] = 1
    positions[:, 1, 0] = np.arange(5)
    last_seen[:, 1] = np.arange(5)
    visible[:, 1] = 1
    return Tracks(positions, last_seen, visible, np.arange(5.0))


def test_mean_velocities():
    tracks = make_tracks()
    velocities = mean_velocities(tracks.positions, tracks.visible, 0.5)
    np.testing.assert_array_equal(velocities, [[0.5, 0]] * 4)
    assert np.all(mean_velocities(tracks.positions, np.zeros((5, 22)), 0.5) == 0)


def test_keepers_do_not_contribute_velocity():
    tracks = make_tracks()
    visible = np.zeros((5, 22))
    visible[:, 20] = 1
    assert np.all(mean_velocities(tracks.positions, visible, 1.0) == 0)


def test_linear_endpoints_and_midpoint():
    filled = interpolate_tracks(make_tracks(), velocity_weight=0)
    for player in (0, 20):
        np.testing.assert_array_equal(filled[[0, 2, 4], player], [[0, 0], [5, 2], [10, 4]])


def test_velocity_correction():
    tracks = make_tracks()
    before = tracks.positions.copy()
    filled = interpolate_tracks(tracks, velocity_weight=0.6)
    np.testing.assert_allclose(filled[:, 0, 0], [0, 2.65, 5.3, 7.95, 10])
    np.testing.assert_allclose(filled[2, 20], [5, 2])  # keepers stay linear
    np.testing.assert_array_equal(tracks.positions, before)


def test_hold_last_position():
    held = hold_last_position(make_tracks())
    np.testing.assert_array_equal(held[:, 0, 0], [0, 0, 0, 0, 10])
