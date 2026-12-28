"""Loading and interpreting StatsBomb 360 open data."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .tracker import PITCH, Observation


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


def frame_event(match: Match, frame: dict) -> dict:
    """Return the event a 360 frame belongs to."""
    return match.events[match.event_index[frame["event_uuid"]]]


def _mirror(locations: np.ndarray) -> None:
    """Rotate locations by 180 degrees about the pitch centre, in place."""
    for axis, size in enumerate(PITCH):
        locations[:, axis] = size - locations[:, axis]


def _filter_keeper(keeper: np.ndarray, side: str | None) -> np.ndarray:
    """Drop a keeper at the wrong end of the pitch, or an ambiguous set of keepers."""
    if len(keeper) > 0:
        wrong_end = (side == "low" and keeper[0, 0] > 80) or (side == "high" and keeper[0, 0] < 40)
        # Exactly 2 or 3 detections are ignored.
        if wrong_end or keeper.shape in ((2, 2), (3, 2)):
            return np.empty((0, 2))
    return keeper.reshape((-1, 2))


def observe(match: Match, frame: dict, reference_team: str, side: str | None) -> Observation:
    """Split a frame into teams, oriented as seen by ``reference_team``.

    Args:
        match: The match containing the frame.
        frame: A 360 frame.
        reference_team: Name of the team whose attacking direction is kept.
        side: End occupied by the reference team, used to reject implausible
            keepers; ``None`` disables the check.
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

    opponent_side = {"low": "high", "high": "low", None: None}[side]
    time = 60 * event["minute"] + event["second"] - 45 * 60 * (event["period"] - 1)
    return Observation(
        team,
        _filter_keeper(team_keeper, side),
        opponents,
        _filter_keeper(opponent_keeper, opponent_side),
        ball,
        time,
    )
