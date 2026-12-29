"""Present a processed StatsBomb match as a table or as pictures of single moments."""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from .analysis import plot_frame
from .statsbomb import Match, frame_event, frames_in_play, reference_team

_PERIODS = {1: "First half", 2: "Second half", 3: "Extra time 1", 4: "Extra time 2"}


def team_names(match: Match) -> tuple[str, str]:
    """Return the reference team, which attacks left to right, and its opponents."""
    reference = reference_team(match)
    others = {event["team"]["name"] for event in match.events} - {reference}
    return reference, *others


def positions_table(match: Match, positions: np.ndarray, visible: np.ndarray) -> pd.DataFrame:
    """Return one row per player per frame, from the output of ``process_match``.

    ``x`` runs from 0 to 120 and ``y`` from 0 to 80, with the same team attacking towards
    ``x = 120`` throughout. ``player`` is an arbitrary number from 1 to 11 within the team,
    with the goalkeeper as 1; it is not a shirt number. ``seen`` is False for estimates.
    """
    teams = team_names(match)
    events = [frame_event(match, frame) for frame in frames_in_play(match)]
    n_frames, n_players = visible.shape
    columns = {
        "period": [_PERIODS[event["period"]] for event in events],
        "minute": [event["minute"] for event in events],
        "second": [event["second"] for event in events],
        "event": [event["type"]["name"].rstrip("*") for event in events],
        "event_team": [event["team"]["name"] for event in events],
        "event_id": [event["id"] for event in events],
    }
    table = pd.DataFrame({name: np.repeat(values, n_players) for name, values in columns.items()})
    slots = [(team, number) for team in teams for number in range(2, 12)]
    slots += [(team, 1) for team in teams]
    table["team"] = [team for team, _ in slots] * n_frames
    table["player"] = [number for _, number in slots] * n_frames
    table["x"] = positions[:, :, 0].ravel().round(1)
    table["y"] = positions[:, :, 1].ravel().round(1)
    table["seen"] = visible.ravel() == 1
    return table


def plot_moment(
    match: Match, positions: np.ndarray, visible: np.ndarray, index: int, ax: Axes | None = None
) -> Axes:
    """Draw all 22 players at one frame, titled with the match time and event."""
    event = frame_event(match, frames_in_play(match)[index])
    title = (
        f"{_PERIODS[event['period']]}, {event['minute']}:{event['second']:02d}  |  "
        f"{event['type']['name'].rstrip('*')} ({event['team']['name']})"
    )
    return plot_frame(positions, visible, index, teams=team_names(match), title=title, ax=ax)
