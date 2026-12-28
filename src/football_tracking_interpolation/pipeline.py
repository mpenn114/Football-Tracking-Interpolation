"""End-to-end processing of StatsBomb 360 matches."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from statsmodels.tsa.arima.model import ARIMAResults
from tqdm import tqdm

from .models import load_models
from .smoothing import interpolate_tracks
from .statsbomb import Match, frame_event, frame_positions, load_match, observe
from .tracker import PITCH, team_side, track

Models = tuple[ARIMAResults, ARIMAResults]


def _reference_team(match: Match) -> str:
    return frame_event(match, match.frames[0])["team"]["name"]


def _period_frames(match: Match, period: int) -> list[dict]:
    return [f for f in match.frames if frame_event(match, f)["period"] == period]


def ball_path(match: Match, period: int, reference_team: str) -> np.ndarray:
    """Return the smoothed ball location for each second of a period.

    The actor's location stands in for the ball. The result is indexed by second,
    although the tracker reads it by frame number.
    """
    times: list[float] = []
    locations: list[np.ndarray] = []
    for frame in _period_frames(match, period):
        observation = observe(match, frame, reference_team, None)
        if times and observation.time == times[-1]:
            continue
        locations.append(observation.ball[0] if len(observation.ball) else locations[-1])
        times.append(observation.time)

    seconds = np.arange(int(np.max(times)))
    stacked = np.array(locations)
    path = np.zeros((len(seconds), 2))
    for axis in range(2):
        path[:, axis] = np.interp(seconds, times, stacked[:, axis])
    # A scalar sigma smooths across the x/y axis as well as along time.
    return gaussian_filter(path, sigma=4)


def process_period(
    match: Match, period: int, models: Models, progress: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate all players' positions in one period.

    Returns:
        ``(positions, visible)`` with shapes ``(T, 22, 2)`` and ``(T, 22)``.
    """
    reference_team = _reference_team(match)
    ball = ball_path(match, period, reference_team)

    observations = []
    side = None
    for frame in _period_frames(match, period):
        observations.append(observe(match, frame, reference_team, side))
        if side is None:
            side = team_side(observations[0].team)

    tracks = track(observations, ball, models, progress=progress)
    return interpolate_tracks(tracks), tracks.visible


def process_match(
    match: Match, models: Models, progress: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Process periods 1 and 2, plus extra time if frames remain after them."""
    results = [process_period(match, period, models, progress) for period in (1, 2)]
    if len(match.frames) > sum(len(positions) for positions, _ in results):
        results += [process_period(match, period, models, progress) for period in (3, 4)]
    positions, visible = (np.concatenate(arrays) for arrays in zip(*results, strict=True))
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

    Frames follow ``match.frames`` order and are paired with ``positions`` by
    index; any beyond ``len(positions)`` are dropped.
    """
    output = []
    for frame, frame_locations, frame_visible in zip(
        match.frames, positions, visible, strict=False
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
