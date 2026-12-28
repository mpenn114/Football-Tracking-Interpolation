"""Fill in the positions of players between the frames in which they are seen."""

from collections.abc import Iterator

import numpy as np

from .tracker import Tracks

_N_OUTFIELD = 20


def mean_velocities(positions: np.ndarray, visible: np.ndarray, weight: float) -> np.ndarray:
    """Weighted mean step of the outfielders seen in both of two consecutive frames.

    Returns a ``(T - 1, 2)`` array, zero where no outfielder was seen in both.
    """
    outfield = np.arange(positions.shape[1]) < _N_OUTFIELD
    velocities = np.zeros((len(positions) - 1, 2))
    for n in range(len(velocities)):
        allowed = (visible[n] == 1) & (visible[n + 1] == 1) & outfield
        if np.sum(allowed) > 0:
            velocities[n] = np.mean(positions[n + 1, allowed] - positions[n, allowed], 0) * weight
    return velocities


def _gaps(tracks: Tracks) -> Iterator[tuple[int, int, int]]:
    """Yield ``(player, start, stop)`` spans between sightings that need filling."""
    n_frames = len(tracks.positions)
    for player in range(tracks.positions.shape[1]):
        seen = np.arange(n_frames)[tracks.visible[:, player] == 1]
        seen = np.append(seen, n_frames - 1)
        for start, stop in zip(seen[:-1], seen[1:], strict=True):
            if tracks.last_seen[stop, player] != tracks.last_seen[start, player]:
                yield player, start, stop


def interpolate_tracks(tracks: Tracks, velocity_weight: float = 0.6) -> np.ndarray:
    """Interpolate between sightings, following the visible players' mean movement.

    Keepers, and all players when ``velocity_weight`` is 0, move linearly in time.
    """
    velocities = mean_velocities(tracks.positions, tracks.visible, velocity_weight)
    filled = np.copy(tracks.positions)
    for player, start, stop in _gaps(tracks):
        t_start = tracks.last_seen[start, player]
        t_stop = tracks.last_seen[stop, player]
        p_start = tracks.positions[start, player]
        p_stop = tracks.positions[stop, player]
        fraction = (tracks.times[start:stop] - t_start) / (t_stop - t_start)

        if player < _N_OUTFIELD:
            steps = velocities[start : stop - 1]
            total = np.sum(steps, 0)
            shifts = np.append([[0, 0]], np.cumsum(steps, 0), axis=0)
            for axis in range(2):
                filled[start:stop, player, axis] = (
                    fraction * (p_stop[axis] - p_start[axis] - total[axis])
                    + p_start[axis]
                    + shifts[:, axis]
                )
        else:
            for axis in range(2):
                filled[start:stop, player, axis] = (
                    fraction * (p_stop[axis] - p_start[axis]) + p_start[axis]
                )
    return filled


def hold_last_position(tracks: Tracks) -> np.ndarray:
    """Keep each player where last seen until the next sighting."""
    held = np.copy(tracks.positions)
    for player, start, stop in _gaps(tracks):
        held[start:stop, player] = tracks.positions[start, player]
    return held
