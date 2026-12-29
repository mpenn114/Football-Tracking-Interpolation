"""Loading and interpreting StatsBomb 360 open data."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .tracker import PITCH, Observation

# Minute at which each period nominally starts (two halves, extra time, penalties).
PERIOD_START = {1: 0, 2: 45, 3: 90, 4: 105, 5: 120}


class Match(NamedTuple):
    """The 360 frames and events of one match."""

    frames: list[dict]
    events: list[dict]
    event_index: dict[str, int]


def _strip_nulls(text: str) -> str:
    return text.replace("\x00lse", "").replace("\x00", "")


def _repair_unclosed_area(text: str) -> str:
    text = text.replace('\x00 0.0, 80.0 ],\n  "freeze_frame" : [', "0.0, 80.0 ]},")
    return text.replace("\x00", "")


def _repair_known_corruptions(text: str) -> str:
    text = text.replace(
        '\x00r" : false,\n    "keeper" : false,\n    "location" : '
        "[ 89.65213668295611, 43.49361697801779 ]\n  },",
        '"freeze_frame":[',
    )
    area = (
        ' "visible_area" : [ 61.0396536912917, 80.0, 58.7798520016688, 11.5724945829715, '
        "82.5839064198706, 0.0, 83.8"
    )
    text = text.replace(area + "\x00", area + "],")
    return text.replace("\x00", "")


def _parse_frames(path: Path) -> list[dict]:
    """Parse a 360 file, repairing the corruptions present in some published files."""
    text = path.read_text(encoding="utf-8")
    repairs: tuple[Callable[[str], str], ...] = (
        lambda t: t,
        _strip_nulls,
        _repair_unclosed_area,
    )
    for repair in repairs:
        try:
            return json.loads(repair(text))
        except json.JSONDecodeError:
            continue
    return json.loads(_repair_known_corruptions(text))


def load_match(filename: str, data_dir: Path | str = "open-data/data") -> Match:
    """Load ``three-sixty/<filename>`` and ``events/<filename>`` from ``data_dir``."""
    data_dir = Path(data_dir)
    frames = _parse_frames(data_dir / "three-sixty" / filename)
    events = json.loads((data_dir / "events" / filename).read_text(encoding="utf-8"))
    event_index = {event["id"]: n for n, event in enumerate(events)}
    return Match(frames, events, event_index)


def frame_positions(
    frame: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(locations, teammates, keepers, actors)`` arrays for a 360 frame."""
    players = frame["freeze_frame"]
    locations, teammates, keepers, actors = (
        np.array([player[key] for player in players])
        for key in ("location", "teammate", "keeper", "actor")
    )
    return locations, teammates, keepers, actors


def frames_in_play(match: Match, period: int | None = None) -> list[dict]:
    """Return the frames of one period, or of all periods except a penalty shoot-out."""
    periods = (1, 2, 3, 4) if period is None else (period,)
    return [frame for frame in match.frames if frame_event(match, frame)["period"] in periods]


def frame_event(match: Match, frame: dict) -> dict:
    """Return the event a 360 frame belongs to."""
    return match.events[match.event_index[frame["event_uuid"]]]


def reference_team(match: Match) -> str:
    """Return the name of the team whose attacking direction positions are given in."""
    return frame_event(match, match.frames[0])["team"]["name"]


def _mirror(locations: np.ndarray) -> None:
    """Rotate locations by 180 degrees about the pitch centre, in place."""
    for axis, size in enumerate(PITCH):
        locations[:, axis] = size - locations[:, axis]


def _filter_keeper(keeper: np.ndarray, end: int) -> np.ndarray:
    """Drop a keeper far from their own goal at x = ``end``, or an ambiguous set of keepers."""
    if len(keeper) != 1 or abs(keeper[0, 0] - end) > 80:
        return np.empty((0, 2))
    return keeper


def observe(match: Match, frame: dict, reference_team: str) -> Observation:
    """Split a frame into teams, oriented so that ``reference_team`` attacks towards high x.

    StatsBomb coordinates have the team in possession of the event attacking that way
    in every period, so the reference team's keeper is always near x = 0.

    Args:
        match: The match containing the frame.
        frame: A 360 frame.
        reference_team: Name of the team whose attacking direction is used.
    """
    locations, teammates, keepers, actors = frame_positions(frame)
    event = frame_event(match, frame)
    reference_has_event = reference_team == event["team"]["name"]
    if reference_has_event:
        own = teammates
        expected = event["location"]
    else:
        own = ~teammates
        _mirror(locations)
        expected = np.array(PITCH) - event["location"]

    team = locations[own & ~keepers]
    opponents = locations[~own & ~keepers]
    team_keeper = locations[own & keepers]
    opponent_keeper = locations[~own & keepers]
    ball = locations[actors]

    # Some frames are recorded in the opposite orientation to their event.
    actor = locations[actors]
    alternative = np.array(PITCH) - expected
    if np.sum(np.abs(actor - expected)) > np.sum(np.abs(actor - alternative)) + 5:
        for group in (team, opponents, team_keeper, opponent_keeper, ball):
            _mirror(group)

    time = 60 * (event["minute"] - PERIOD_START[event["period"]]) + event["second"]
    return Observation(
        team,
        _filter_keeper(team_keeper, 0),
        opponents,
        _filter_keeper(opponent_keeper, PITCH[0]),
        ball,
        time,
    )
