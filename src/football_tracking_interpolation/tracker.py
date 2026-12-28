"""Assign anonymous per-frame detections to 22 persistent player slots.

Slots 0-9 hold the reference team's outfielders, 10-19 the opponents' outfielders,
20 the reference team's keeper and 21 the opposing keeper.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from statsmodels.tsa.arima.model import ARIMAResults
from tqdm import tqdm

PITCH = (120, 80)
HIDDEN_TIME = -10

_N_PLAYERS = 22
_N_OUTFIELD = 20
_TEAM_SIZE = 10
_HISTORY = 100


class Observation(NamedTuple):
    """Detections visible in one frame, each location array having shape ``(k, 2)``."""

    team: np.ndarray
    team_keeper: np.ndarray
    opponents: np.ndarray
    opponent_keeper: np.ndarray
    ball: np.ndarray
    time: float


@dataclass
class Tracks:
    """Raw tracking state for ``T`` frames."""

    positions: np.ndarray  # (T, 22, 2) last known location of each slot
    last_seen: np.ndarray  # (T, 22) time each slot was last observed
    visible: np.ndarray  # (T, 22) 1 where the slot was observed in that frame
    times: np.ndarray  # (T,) time of each frame


def initial_sides(observation: Observation) -> tuple[str, str]:
    """Return the end, ``"low"`` or ``"high"`` x, that each team starts at.

    A team with nobody in view is assumed to be opposite the other one.
    """
    opposite = {"low": "high", "high": "low"}
    team, opponents = (
        ("high" if np.mean(players[:, 0]) > PITCH[0] / 2 else "low") if len(players) else None
        for players in (observation.team, observation.opponents)
    )
    team = team or opposite.get(opponents, "low")
    return team, opponents or opposite[team]


def log_likelihood(x: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> float:
    """Gaussian log-likelihood of a location, up to the method's constant and scaling."""
    return np.sum(-(np.square(x - mean)) / (2 * (sd**2)) - np.log(sd**2))


def _forecast(
    model: ARIMAResults,
    series: np.ndarray,
    exog: np.ndarray,
    future_exog: np.ndarray,
    start: int,
    end: int,
) -> tuple[float, float]:
    results = model.apply(series, exog=exog)
    prediction = results.get_prediction(start=start, end=end, exog=future_exog)
    return prediction.predicted_mean[-1], prediction.se_mean[-1]


def predict(
    positions: np.ndarray,
    last_seen: np.ndarray,
    frame: int,
    ball: np.ndarray,
    models: tuple[ARIMAResults, ARIMAResults],
) -> np.ndarray:
    """Forecast every outfielder's location at ``frame`` from the preceding frames.

    Args:
        positions: ``(T, 22, 2)`` positions, filled at least up to ``frame``.
        last_seen: ``(T, 22)`` observation times. **Modified in place**: in the
            rows used as history, outfielders' ``HIDDEN_TIME`` entries become 0.
        frame: Index of the frame being predicted (at least 1).
        ball: ``(T, 2)`` ball location in each frame, the exogenous variable.
        models: The ``(x, y)`` models.

    Returns:
        ``(20, 2, 2)`` array indexed by player, axis and (mean, standard error).
    """
    first = max(frame - _HISTORY, 0)
    history = positions[first:frame]
    history_times = last_seen[first:frame]
    ball = ball[first:]
    curr = len(history)

    outputs = np.zeros((_N_OUTFIELD, 2, 2))
    for player in range(_N_OUTFIELD):
        times = history_times[:, player]  # a view, so the write below persists
        times[times == HIDDEN_TIME] = 0
        previous = np.append(-50, times[:-1])
        observed = np.flatnonzero(times != previous)
        for axis in range(2):
            path = history[:, player, axis]
            if len(path) <= 1:
                outputs[player, axis] = path[-1], (frame + 1) * 4
                continue

            index = np.max(observed)
            fallback = path[-1], (curr - index) * 4
            outputs[player, axis] = fallback
            if curr - index <= 1 or index <= 1:
                continue

            exog = ball[:curr, axis]
            smoothed = np.zeros(curr)
            for start, stop in zip(observed[:-1], observed[1:], strict=True):
                smoothed[start:stop] = np.linspace(path[start], path[stop], stop - start)
            smoothed[index] = path[index]
            try:
                outputs[player, axis] = _forecast(
                    models[axis],
                    smoothed[: index + 1],
                    exog[: index + 1],
                    ball[index + 1 : curr + 1, axis],
                    index,
                    curr,
                )
            except (ValueError, IndexError, np.linalg.LinAlgError):
                outputs[player, axis] = fallback
    return outputs


def _initialise(
    observation: Observation,
    sides: tuple[str, str],
    positions: np.ndarray,
    last_seen: np.ndarray,
    visible: np.ndarray,
) -> None:
    """Fill the first frame's state in place, spreading unseen players across the pitch."""
    teams = (
        (observation.team, observation.team_keeper),
        (observation.opponents, observation.opponent_keeper),
    )
    for team, ((players, keeper), side) in enumerate(zip(teams, sides, strict=True)):
        first = team * _TEAM_SIZE
        last = first + _TEAM_SIZE
        players = players[:_TEAM_SIZE]
        unseen = first + len(players)
        positions[first:unseen] = players
        last_seen[first:unseen] = 0
        visible[first:unseen] = 1
        positions[unseen:last, 0] = 90 if side == "high" else 30
        positions[unseen:last, 1] = np.linspace(0, PITCH[1], last - unseen + 2)[1:-1]

        slot = _N_OUTFIELD + team
        if len(keeper) > 0:
            positions[slot] = keeper
            last_seen[slot] = 0
            visible[slot] = 1
        else:
            positions[slot] = [110 if side == "high" else 10, PITCH[1] / 2]


def _update(
    observation: Observation,
    predictions: np.ndarray,
    positions: np.ndarray,
    last_seen: np.ndarray,
    visible: np.ndarray,
) -> None:
    """Assign one frame's detections to slots, updating the state in place."""
    for team, players in enumerate((observation.team, observation.opponents)):
        offset = team * _TEAM_SIZE
        scores = np.zeros((_TEAM_SIZE, len(players)))
        for slot in range(_TEAM_SIZE):
            mean, sd = predictions[offset + slot, :, 0], predictions[offset + slot, :, 1]
            for detection, location in enumerate(players):
                scores[slot, detection] = log_likelihood(location, mean, sd)
        for slot, detection in zip(*linear_sum_assignment(-scores), strict=True):
            positions[offset + slot] = players[detection]
            last_seen[offset + slot] = observation.time
            visible[offset + slot] = 1

    for slot, keeper in enumerate(
        (observation.team_keeper, observation.opponent_keeper), start=_N_OUTFIELD
    ):
        if len(keeper) > 0:
            positions[slot] = keeper
            last_seen[slot] = observation.time
            visible[slot] = 1


def track(
    observations: Sequence[Observation],
    ball: np.ndarray,
    models: tuple[ARIMAResults, ARIMAResults],
    sides: tuple[str, str] | None = None,
    progress: bool = False,
) -> Tracks:
    """Track all 22 players through a sequence of observations.

    ``ball`` holds the ball location in each observation's frame. ``sides`` gives the
    end, ``"low"`` or ``"high"`` x, that each team defends; by default it is guessed
    from the first observation.

    Note that ``last_seen`` rows are revised by later frames (see :func:`predict`),
    so dropping trailing frames from the result differs from not tracking them.
    """
    n_frames = len(observations)
    positions = np.zeros((n_frames, _N_PLAYERS, 2))
    last_seen = np.zeros((n_frames, _N_PLAYERS))
    visible = np.zeros((n_frames, _N_PLAYERS))
    times = np.zeros(n_frames)

    current_positions = np.zeros((_N_PLAYERS, 2))
    current_last_seen = HIDDEN_TIME * np.ones(_N_PLAYERS)
    for frame, observation in enumerate(tqdm(observations, disable=not progress)):
        if frame == 0:
            _initialise(
                observation,
                sides or initial_sides(observation),
                current_positions,
                current_last_seen,
                visible[0],
            )
        else:
            predictions = predict(positions, last_seen, frame, ball, models)
            _update(observation, predictions, current_positions, current_last_seen, visible[frame])
            times[frame] = observation.time
        positions[frame] = current_positions
        last_seen[frame] = current_last_seen

    return Tracks(positions, last_seen, visible, times)
