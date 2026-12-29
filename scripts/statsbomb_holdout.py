"""Estimate accuracy on StatsBomb data by hiding players the camera did see.

    python scripts/statsbomb_holdout.py MATCH_ID PERIOD [--data-dir open-data/data]

Outfielders more than ``RADIUS`` from the event are removed from every frame but the first,
and the estimates are compared with where they really were. Takes a few minutes.
"""

import argparse

import numpy as np
from scipy.optimize import linear_sum_assignment

from football_tracking_interpolation import load_match, load_models, process_period
from football_tracking_interpolation.statsbomb import (
    Match,
    frame_positions,
    frames_in_play,
    observe,
    reference_team,
)

RADIUS = 20


def narrow(frame: dict) -> dict:
    """Return the frame with only the players near the actor."""
    locations, _, _, actors = frame_positions(frame)
    if not actors.any():
        return frame
    near = np.linalg.norm(locations - locations[actors][0], axis=1) < RADIUS
    players = [p for p, keep in zip(frame["freeze_frame"], near, strict=True) if keep]
    return {**frame, "freeze_frame": players}


def holdout_errors(match: Match, period: int) -> np.ndarray:
    """Return the distance from each hidden outfielder to its matched estimate."""
    team = reference_team(match)
    full = frames_in_play(match, period)
    kept = [full[0], *map(narrow, full[1:])]
    # The match's first frame sets the direction of play, so it has to stay first.
    hidden_match = match._replace(frames=[match.frames[0], *kept] if period != 1 else kept)
    positions, visible = process_period(hidden_match, period, load_models())

    errors = []
    for step, (before, after) in enumerate(zip(full, kept, strict=True)):
        seen, left = observe(match, before, team), observe(match, after, team)
        for first, players, remaining in (
            (0, seen.team, left.team),
            (10, seen.opponents, left.opponents),
        ):
            hidden = [p for p in players if not (np.abs(remaining - p).sum(axis=1) < 1e-6).any()]
            slots = first + np.flatnonzero(visible[step, first : first + 10] == 0)
            if hidden and len(slots):
                offsets = np.array(hidden)[:, None] - positions[step, slots][None]
                distances = np.linalg.norm(offsets, axis=2)
                errors.extend(distances[linear_sum_assignment(distances)])
    return np.array(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("match_id", type=int)
    parser.add_argument("period", type=int, choices=(1, 2, 3, 4))
    parser.add_argument("--data-dir", default="open-data/data")
    args = parser.parse_args()
    errors = holdout_errors(load_match(f"{args.match_id}.json", args.data_dir), args.period)
    print(f"{len(errors)} hidden positions: mean error {errors.mean():.2f}, ", end="")
    print(f"median {np.median(errors):.2f}, {np.mean(errors < 10):.0%} within 10")
