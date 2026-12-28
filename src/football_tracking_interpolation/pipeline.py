"""End-to-end processing of StatsBomb 360 matches."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from statsmodels.tsa.arima.model import ARIMAResults
from tqdm import tqdm

from .models import load_models
from .smoothing import interpolate_tracks
from .statsbomb import (
    Match,
    frame_event,
    frame_positions,
    frames_in_play,
    load_match,
    observe,
    reference_team,
)
from .tracker import PITCH, Observation, track

Models = tuple[ARIMAResults, ARIMAResults]


def ball_path(observations: Sequence[Observation]) -> np.ndarray:
    """Return the smoothed ball location in each frame of a period, shape ``(T, 2)``.

    ``observations`` must be in time order. The actor's location stands in for the
    ball. Smoothing is done on a regular one-second grid, which is then read at the
    time of each frame.
    """
    times: list[float] = []  # distinct times, with the ball location at each
    locations: list[np.ndarray] = []
    for observation in observations:
        if times and observation.time == times[-1]:
            continue
        if len(observation.ball):
            locations.append(observation.ball[0])
        elif locations:
            locations.append(locations[-1])
        else:
            continue
        times.append(observation.time)
    if not locations:
        raise ValueError("No ball locations in this period")

    seconds = np.arange(int(times[0]), int(times[-1]) + 1)
    path = np.column_stack([np.interp(seconds, times, axis) for axis in np.array(locations).T])
    path = gaussian_filter(path, sigma=(4, 0))  # along time only
    frame_times = [observation.time for observation in observations]
    return np.column_stack([np.interp(frame_times, seconds, axis) for axis in path.T])


def process_period(
    match: Match, period: int, models: Models, progress: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate all players' positions in one period.

    Returns:
        ``(positions, visible)`` with shapes ``(T, 22, 2)`` and ``(T, 22)``, in the
        order of ``frames_in_play(match, period)``.
    """
    team = reference_team(match)
    observations = [observe(match, frame, team) for frame in frames_in_play(match, period)]
    # A few events, such as some at the end of a period, are recorded out of time order.
    order = np.argsort([observation.time for observation in observations], kind="stable")
    observations = [observations[i] for i in order]

    tracks = track(
        observations, ball_path(observations), models, sides=("low", "high"), progress=progress
    )
    original_order = np.argsort(order)
    return interpolate_tracks(tracks)[original_order], tracks.visible[original_order]


def process_match(
    match: Match, models: Models, progress: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate all players' positions in every period except a penalty shoot-out.

    Returns:
        ``(positions, visible)`` with shapes ``(T, 22, 2)`` and ``(T, 22)``, in the
        order of ``frames_in_play(match)``.
    """
    periods = np.array([frame_event(match, frame)["period"] for frame in frames_in_play(match)])
    positions = np.zeros((len(periods), 22, 2))
    visible = np.zeros((len(periods), 22))
    for period in np.unique(periods):
        rows = periods == period
        positions[rows], visible[rows] = process_period(match, period, models, progress)
    return positions, visible


def _locate_actor(frame: dict, positions: np.ndarray) -> tuple[int, bool]:
    """Find the actor's slot and whether the frame is rotated relative to ``positions``.

    The slot is -1 (treated as the reference team) if it cannot be identified.
    """
    locations, _, keepers, actors = frame_positions(frame)
    actor = locations[actors]
    if len(actor) == 0:
        actor = np.array([[-100, -100]])
    mirrored = np.array([PITCH[0] - actor[0, 0], PITCH[1] - actor[0, 1]])

    for target, shifted in ((actor, False), (mirrored, True)):
        try:
            matches = np.where(np.sum(np.abs(positions - target), 1) < 1e-4)[0]
        except ValueError:  # several actors do not broadcast
            continue
        if len(matches):
            return matches[0], shifted

    median_x = np.median(positions[:, 0])
    shifted = not np.abs(median_x - actor[0, 0]) < np.abs(PITCH[0] - median_x - actor[0, 0])
    if np.sum(actors & keepers) > 0:
        return np.argmin(np.abs(positions[20:, 0] - actor[0, 0])) + 20, shifted
    return -1, shifted


def _hidden_players(
    positions: np.ndarray, visible: np.ndarray, actor_slot: int, shifted: bool
) -> list[dict]:
    """Freeze-frame entries for the players not visible in a frame."""
    actor_is_reference = bool(actor_slot < 10 or actor_slot == 20)
    players = []
    for slot in np.flatnonzero(visible == 0):
        is_reference = slot < 10 or slot == 20
        if shifted:
            location = [PITCH[0] - positions[slot, 0], PITCH[1] - positions[slot, 1]]
        else:
            location = list(positions[slot])
        players.append(
            {
                "teammate": actor_is_reference if is_reference else not actor_is_reference,
                "actor": False,
                "keeper": bool(slot >= 20),
                "location": location,
                "visible": False,
            }
        )
    return players


def build_output(match: Match, positions: np.ndarray, visible: np.ndarray) -> list[dict]:
    """Return the match's 360 frames with the unseen players added.

    ``positions`` and ``visible`` are those returned by :func:`process_match`.
    Penalty shoot-out frames are left out.
    """
    output = []
    for frame, frame_locations, frame_visible in zip(
        frames_in_play(match), positions, visible, strict=True
    ):
        slot, shifted = _locate_actor(frame, frame_locations)
        seen = [{**player, "visible": True} for player in frame["freeze_frame"]]
        output.append(
            {
                "event_uuid": frame["event_uuid"],
                "visible_area": frame["visible_area"],
                "freeze_frame": seen
                + _hidden_players(frame_locations, frame_visible, slot, shifted),
            }
        )
    return output


def process_file(
    filename: str, data_dir: Path | str, output_dir: Path | str, models: Models
) -> Path:
    """Process one match and write ``output_dir/filename``."""
    match = load_match(filename, data_dir)
    positions, visible = process_match(match, models)
    output_path = Path(output_dir) / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(build_output(match, positions, visible)), encoding="utf-8")
    return output_path


def process_directory(
    data_dir: Path | str = "open-data/data",
    output_dir: Path | str = "Outputs",
    models: Models | None = None,
) -> list[Path]:
    """Process every match in ``data_dir`` that has no output yet.

    Returns the paths written.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        path.name
        for path in sorted((Path(data_dir) / "three-sixty").glob("*.json"))
        if not (output_dir / path.name).is_file()
    ]
    if pending and models is None:
        models = load_models()
    return [process_file(name, data_dir, output_dir, models) for name in tqdm(pending)]
