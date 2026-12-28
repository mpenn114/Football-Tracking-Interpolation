"""Evaluation of the tracker against Metrica ground truth."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

from .metrica import TrackingData, camera_view
from .smoothing import hold_last_position, interpolate_tracks
from .tracker import InitialLayout, Tracks, track

FRAMES_PER_STEP = 25
_MAX_STEPS = 15000
# Steps left unscored at the start and end of a half.
_MARGIN = 30
_WEIGHTS = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
_DEFAULT_WEIGHT = 0.6


@dataclass
class ErrorSummary:
    """Accuracy over all non-zero (off-camera) errors."""

    within_5m: float  # percentage
    within_10m: float  # percentage
    rmse: float  # metres
    mae: float  # metres


def track_half(data: TrackingData, half: int, models, progress: bool = False) -> Tracks:
    """Run the tracker on one half, sampled every ``FRAMES_PER_STEP`` frames."""
    steps = min(_MAX_STEPS, int(np.around(len(data.home) / FRAMES_PER_STEP)) - 2)
    observations = [
        camera_view(data, FRAMES_PER_STEP * step, step * FRAMES_PER_STEP / 25)
        for step in range(steps)
    ]
    # The filter runs over the zero-padded buffer and across both axes (which
    # mixes x with y); the published results depend on both.
    ball = np.zeros((_MAX_STEPS, 2))
    for step, observation in enumerate(observations):
        ball[step] = observation.ball
    ball = gaussian_filter(ball, sigma=4)[:steps]

    tracks = track(
        observations,
        ball,
        models,
        layout=InitialLayout(
            overwrite_last_seen_player=True,
            fixed_sides=half == 2,
            fixed_keepers=True,
        ),
        min_unique_ball_values=3 if half == 2 else 0,
        progress=progress,
    )
    # The last step is tracked (it updates earlier ``last_seen`` rows) but dropped.
    return Tracks(
        positions=tracks.positions[:-1],
        last_seen=tracks.last_seen[:-1],
        visible=tracks.visible[:-1],
        times=tracks.times[:-1],
    )


def matched_squared_errors(
    positions: np.ndarray, data: TrackingData, out_of_phase: bool = False
) -> np.ndarray:
    """Squared error of each outfielder after optimal matching within each team.

    ``positions`` is ``(T, 22, 2)``. With ``out_of_phase`` the estimate midway
    between consecutive steps is compared with the truth midway between them.
    The first and last 30 rows of the ``(T, 20)`` result are left at zero.
    """
    errors = np.zeros((len(positions), 20))
    offset = FRAMES_PER_STEP // 2 if out_of_phase else 0
    for step in range(_MARGIN, len(positions) - _MARGIN):
        guess = positions[step, :20]
        if out_of_phase:
            guess = 0.5 * (guess + positions[step + 1, :20])
        frame = step * FRAMES_PER_STEP + offset
        for first, truth in ((0, data.home), (10, data.away)):
            difference = truth[frame].reshape((10, 1, 2)) - guess[first : first + 10]
            cost = np.square(difference).sum(axis=2)
            errors[step, first : first + 10] = cost[linear_sum_assignment(cost)]
    return errors


def summarise_errors(sq_errors: np.ndarray) -> ErrorSummary:
    """Summarise squared errors, ignoring exact zeros (players on camera)."""
    errors = sq_errors[sq_errors > 0]
    return ErrorSummary(
        within_5m=float(100 * np.sum(errors < 25) / len(errors)),
        within_10m=float(100 * np.sum(errors < 100) / len(errors)),
        rmse=float(np.sqrt(np.mean(errors))),
        mae=float(np.mean(np.sqrt(errors))),
    )


def evaluate_half(
    data: TrackingData,
    half: int,
    models,
    output_dir: str | PathLike[str],
    weights: Sequence[float] = _WEIGHTS,
    progress: bool = False,
) -> dict[str, ErrorSummary]:
    """Track one half, save the squared-error arrays and summarise each.

    Files are written to ``output_dir`` as ``{half}H[_O][_variant].npy``, where
    ``_O`` marks out-of-phase errors and the variant is empty (velocity weight
    0.6), ``no_velocity``, ``static`` or ``mu_{weight}``. The returned
    dictionary is keyed by file name without the extension.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tracks = track_half(data, half, models, progress=progress)
    summaries: dict[str, ErrorSummary] = {}

    def save(errors: np.ndarray, *names: str) -> None:
        summary = summarise_errors(errors)
        for name in names:
            np.save(output / f"{name}.npy", errors)
            summaries[name] = summary

    variants: dict[float, list[str]] = {_DEFAULT_WEIGHT: [""], 0: ["_no_velocity"]}
    for weight in weights:
        variants.setdefault(weight, []).append(f"_mu_{weight}")

    for weight, suffixes in variants.items():
        positions = interpolate_tracks(tracks, velocity_weight=weight)
        for phase, out_of_phase in (("", False), ("_O", True)):
            save(
                matched_squared_errors(positions, data, out_of_phase),
                *(f"{half}H{phase}{suffix}" for suffix in suffixes),
            )

    # The published ``_O_static`` figures are in-phase errors.
    save(
        matched_squared_errors(hold_last_position(tracks), data),
        f"{half}H_static",
        f"{half}H_O_static",
    )
    return summaries
