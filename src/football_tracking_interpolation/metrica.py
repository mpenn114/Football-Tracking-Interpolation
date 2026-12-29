"""Loading Metrica Sports sample tracking data and simulating a broadcast camera.

All coordinates are in metres on a 120 x 80 pitch.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike

import numpy as np
import pandas as pd

from .tracker import PITCH, Observation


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
    """Read one half of one team's raw tracking CSV.

    Returns ``(outfielders, keepers, ball)`` with shapes ``(N, 20)``,
    ``(N, 2)`` and ``(N, 2)``. The ball stays at its last known location
    while it is missing from the data.
    """
    # Three header rows, then: period, frame, time, x/y per squad player, ball x/y.
    data = pd.read_csv(path, skiprows=3, header=None).to_numpy(dtype=float)
    data = data[data[:, 0] == half]

    # Substitutes have empty columns while off the pitch: take the 11 players on it.
    squad = data[:, 3:-2]
    on_pitch = np.argsort(np.isnan(squad), axis=1, kind="stable")[:, :22]
    players = np.nan_to_num(np.take_along_axis(squad, on_pitch, axis=1))
    ball = pd.DataFrame(data[:, -2:]).ffill().fillna(0.5).to_numpy(copy=True)

    players[:, 0::2] *= PITCH[0]
    players[:, 1::2] *= PITCH[1]
    ball *= PITCH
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
