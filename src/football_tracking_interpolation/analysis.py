"""Analysis and plots of the saved squared-error arrays."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle, Rectangle
from scipy.optimize import OptimizeResult, linear_sum_assignment, minimize

from .metrica import TrackingData

_WEIGHTS = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


@dataclass
class GapErrors:
    """Error statistics (metres) indexed by steps from the nearest sighting."""

    mean: np.ndarray
    lower_95: np.ndarray
    upper_95: np.ndarray
    lower_75: np.ndarray
    upper_75: np.ndarray


def load_errors(
    directory: str | PathLike[str], variant: str = "", out_of_phase: bool = False
) -> np.ndarray:
    """Load both halves, trim 30 steps from each end of each and concatenate.

    ``variant`` is ``""``, ``"no_velocity"``, ``"static"`` or ``"mu_<weight>"``.
    """
    stem = "H_O" if out_of_phase else "H"
    suffix = f"_{variant}" if variant else ""
    halves = [np.load(Path(directory) / f"{half}{stem}{suffix}.npy")[30:-30] for half in (1, 2)]
    return np.concatenate(halves)


def mean_error(sq: np.ndarray) -> float:
    """Mean absolute error in metres over the non-zero (off-camera) entries."""
    return float(np.mean(np.sqrt(sq[sq != 0])))


def mean_visible_players(sq: np.ndarray) -> float:
    """Average number of the 20 outfielders on camera (those with zero error)."""
    return float(np.mean(sq == 0) * 20)


def steps_since_visible(visible_mask: np.ndarray) -> np.ndarray:
    """Steps from each entry to the nearest step where that player is visible.

    ``visible_mask`` is ``(T, players)``. A sighting in the past counts however
    old it is; with only a future sighting, or none, the value is at most 300.
    """
    visible = np.asarray(visible_mask).astype(bool)
    length = len(visible)
    steps = np.arange(length)[:, None]
    previous = np.maximum.accumulate(np.where(visible, steps, -1), axis=0)
    upcoming = np.minimum.accumulate(np.where(visible, steps, length)[::-1], axis=0)[::-1]
    times = np.where(previous >= 0, steps - previous, 300).astype(float)
    return np.where(upcoming < length, np.minimum(upcoming - steps, times), times)


def error_by_gap(sq: np.ndarray, max_gap: int = 30) -> GapErrors:
    """Error statistics for gaps of ``0..max_gap`` steps; empty gaps are NaN."""
    times = steps_since_visible(sq == 0)
    stats = np.full((5, max_gap + 1), np.nan)
    for gap in range(max_gap + 1):
        errors = np.sqrt(sq[times == gap])
        if len(errors):
            stats[0, gap] = np.mean(errors)
            for row, q in enumerate((0.025, 0.975, 0.125, 0.875), start=1):
                stats[row, gap] = np.quantile(errors, q)
    return GapErrors(*stats)


def plot_error_distribution(sq: np.ndarray, ax: Axes | None = None) -> Axes:
    """Box plot of the off-camera errors."""
    ax = ax or plt.subplots(figsize=(12, 6))[1]
    line = {"linewidth": 4, "color": "k"}
    ax.boxplot(
        np.sqrt(sq[sq > 0]),
        vert=False,
        boxprops=line,
        whiskerprops=line,
        capprops=line,
        medianprops={"linewidth": 3, "color": "orange"},
        flierprops={"marker": "o", "markerfacecolor": "red", "alpha": 0.2},
    )
    ax.grid(axis="x", linestyle="--", alpha=0.7)
    ax.set(xlabel="Errors (m)", title="In-Phase True Errors", yticks=[])
    return ax


def plot_error_by_gap(sq: np.ndarray, ax: Axes | None = None) -> Axes:
    """Mean error and central intervals against time off camera."""
    ax = ax or plt.subplots(figsize=(12, 6))[1]
    stats = error_by_gap(sq)
    gaps = np.arange(len(stats.mean))
    ax.scatter(gaps, stats.mean, s=200, c="b", label="Mean Error")
    ax.fill_between(gaps, stats.lower_75, stats.upper_75, alpha=0.2, color="k", label="75% CI")
    ax.fill_between(gaps, stats.lower_95, stats.upper_95, alpha=0.1, color="red", label="95% CI")
    ax.grid(linestyle="--", alpha=0.4, color="k")
    ax.set(xlabel="Seconds from nearest observation", ylabel="Error (m)")
    ax.legend(loc="upper left")
    return ax


def plot_velocity_weights(directory: str | PathLike[str], ax: Axes | None = None) -> Axes:
    """In-phase mean absolute error against the velocity weight."""
    ax = ax or plt.subplots(figsize=(12, 6))[1]
    means = [mean_error(load_errors(directory, f"mu_{w}")) for w in _WEIGHTS]
    ax.plot(_WEIGHTS, means, c="b", marker="o")
    ax.set_title("In-Phase MAE as Alpha Varies")
    ax.set(xlabel="Alpha Value", ylabel="MAE (m)")
    return ax


def _draw_pitch(ax: Axes) -> None:
    """Draw markings on a 120 x 80 pitch with y increasing downwards."""
    style = {"fill": False, "edgecolor": "grey"}
    for corner, width, height in (
        ((0, 0), 120, 80),
        ((0, 0), 60, 80),
        ((0, 18), 18, 44),
        ((102, 18), 18, 44),
        ((0, 30), 6, 20),
        ((114, 30), 6, 20),
    ):
        ax.add_patch(Rectangle(corner, width, height, **style))
    ax.add_patch(Circle((60, 40), 10, **style))
    ax.set(xlim=(-2, 122), ylim=(82, -2), xticks=[], yticks=[], aspect="equal")


def plot_frame(
    positions: np.ndarray,
    visible: np.ndarray,
    index: int,
    data: TrackingData | None = None,
    times: np.ndarray | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot the estimated positions at one step.

    Passing ``data`` overlays the true outfield positions; ``times`` (from
    ``steps_since_visible``) labels each outfielder with its time off camera.
    """
    ax = ax or plt.subplots(figsize=(12, 8))[1]
    _draw_pitch(ax)
    seen = visible[index].astype(bool)
    points = positions[index]
    for players, label, colour, faded in (
        (slice(0, 10), "T1", (1, 0, 0, 1), (1, 0.5, 0.5, 0.7)),
        (slice(10, 20), "T2", (0, 1, 1, 1), (0.3, 0.7, 0.7, 0.7)),
        (slice(20, 22), "GK", (0, 0, 0, 1), (0.5, 0.5, 0.5, 1)),
    ):
        team, on = points[players], seen[players]
        ax.scatter(*team[~on].T, s=300, color=faded, label=f"Off-camera ({label})")
        ax.scatter(*team[on].T, s=300, color=colour, label=f"On-camera ({label})")
    if times is not None:
        for player in range(20):
            ax.text(
                *points[player],
                str(int(times[index, player])),
                ha="center",
                va="center",
            )
    if data is not None:
        for truth, label, colour in (
            (data.home, "T1", "red"),
            (data.away, "T2", "darkcyan"),
        ):
            # 25 tracking frames per step.
            ax.scatter(
                *truth[index * 25].reshape((10, 2)).T,
                marker="x",
                s=100,
                color=colour,
                label=f"Truth ({label})",
            )
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return ax


def optimal_template(
    positions: np.ndarray,
    sample_size: int = 5000,
    max_iter: int = 200,
    seed: int | None = None,
) -> tuple[np.ndarray, OptimizeResult]:
    """Fit the fixed ten-player formation that best explains ``(N, 10, 2)`` rows.

    This is the constant-position benchmark. Returns the ``(10, 2)`` template and
    the optimiser result, whose ``fun`` is the matched RMSE over the sample.
    """
    rng = np.random.default_rng(seed)
    if sample_size < len(positions):
        subset = positions[rng.choice(len(positions), size=sample_size, replace=False)]
    else:
        subset = positions

    def rmse(flat: np.ndarray) -> float:
        template = flat.reshape(10, 2)
        total = 0.0
        for row in subset:
            cost = np.linalg.norm(row[:, None, :] - template[None, :, :], axis=2) ** 2
            players, slots = linear_sum_assignment(cost)
            total += np.mean(np.sum((row[players] - template[slots]) ** 2, axis=1))
        return np.sqrt(total / len(subset))

    result = minimize(
        rmse,
        x0=positions.mean(axis=0).reshape(-1),
        method="L-BFGS-B",
        options={"maxiter": max_iter},
    )
    return result.x.reshape(10, 2), result
