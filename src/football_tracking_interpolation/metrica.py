"""Loading Metrica Sports sample tracking data and simulating a broadcast camera.

All coordinates are in metres on a 120 x 80 pitch.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike

import numpy as np
import pandas as pd

from .tracker import Observation


@dataclass
class TrackingData:
    """One half of tracking data for both teams.

    ``home`` and ``away`` hold the ten outfielders as ``(N, 20)`` arrays of
    alternating x, y values; keepers and ``ball`` are ``(N, 2)``.
    """

    home: np.ndarray
    home_keeper: np.ndarray
    away: np.ndarray
    away_keeper: np.ndarray
    ball: np.ndarray


def load_tracking(
    path: str | PathLike[str], half: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one team's raw tracking CSV.

    Returns ``(outfielders, keepers, ball)`` with shapes ``(N, 20)``,
    ``(N, 2)`` and ``(N, 2)``. The first returned row is all zeros and the
    final row of the half is absent.
    """
    # The default chunked type inference must be kept: it leaves ``Period`` as
    # strings in the first chunk, which the comparison below therefore misses.
    data = pd.read_csv(path).to_numpy()[3:]
    players = np.zeros((len(data), 22))
    ball = np.zeros((len(data), 2))
    count = 0
    last_ball = np.array([0.5, 0.5])
    ball_column = data.shape[1] - 2

    for datum in data:
        if datum[0] == 3 - half:
            continue
        # Incremented before writing, so row 0 stays zero and the last row is cut.
        count += 1

        filled = 0
        for m in range(3, ball_column):
            if datum[m] == datum[m]:  # not NaN
                players[count, filled] = datum[m]
                filled += 1
                if filled == 22:
                    break

        for axis in range(2):
            value = datum[ball_column + axis]
            if value == value:
                ball[count, axis] = value
                last_ball[axis] = value
            else:
                ball[count, axis] = last_ball[axis]

    players[:, 0::2] *= 120
    players[:, 1::2] *= 80
    ball[:, 0] *= 120
    ball[:, 1] *= 80
    players = players[:count]
    ball = ball[:count]

    return players[:, 2:], players[:, :2], ball


def load_game(
    home_csv: str | PathLike[str], away_csv: str | PathLike[str], half: int
) -> TrackingData:
    """Load both teams for one half; the ball is taken from the home file."""
    away, away_keeper, _ = load_tracking(away_csv, half)
    home, home_keeper, ball = load_tracking(home_csv, half)
    return TrackingData(home, home_keeper, away, away_keeper, ball)


def _within(positions: np.ndarray, ball: np.ndarray, radius: float) -> np.ndarray:
    """Return the ``(k, 2)`` positions strictly closer than ``radius`` to the ball."""
    points = positions.reshape((-1, 2))
    distance = np.sqrt((points[:, 0] - ball[0]) ** 2 + (points[:, 1] - ball[1]) ** 2)
    return points[distance < radius]


def camera_view(data: TrackingData, frame: int, time: float, radius: float = 30.0) -> Observation:
    """Return what a camera following the ball would see at ``frame``.

    The home side is the reference team. Only players within ``radius`` metres
    of the ball are included.
    """
    ball = data.ball[frame]
    return Observation(
        team=_within(data.home[frame], ball, radius),
        team_keeper=_within(data.home_keeper[frame], ball, radius),
        opponents=_within(data.away[frame], ball, radius),
        opponent_keeper=_within(data.away_keeper[frame], ball, radius),
        ball=ball,
        time=time,
    )
