"""Regenerate everything in ``results/`` from Metrica sample game 1.

    python scripts/update_results.py HOME_CSV AWAY_CSV

Takes several minutes; the two halves run in parallel.
"""

import argparse
import json
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from football_tracking_interpolation import interpolate_tracks, load_game, load_models
from football_tracking_interpolation.analysis import (
    load_errors,
    plot_error_by_gap,
    plot_error_distribution,
    plot_frame,
    plot_velocity_weights,
)
from football_tracking_interpolation.evaluation import (
    evaluate_tracks,
    summarise_errors,
    track_data,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
VARIANTS = {"model": "", "no velocity correction": "no_velocity", "hold last position": "static"}


def evaluate(home: Path, away: Path, half: int, output: Path):
    data = load_game(home, away, half)
    tracks = track_data(data, load_models())
    evaluate_tracks(tracks, data, half, output)
    return data, tracks


def save(ax, name: str) -> None:
    ax.figure.savefig(RESULTS / "figures" / name, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def main(home: Path, away: Path) -> None:
    with tempfile.TemporaryDirectory() as directory, ProcessPoolExecutor(2) as pool:
        errors = Path(directory)
        first, _ = [pool.submit(evaluate, home, away, half, errors) for half in (1, 2)]
        data, tracks = first.result()
        pool.shutdown()  # wait for the second half

        summary = {
            name: {
                phase: asdict(summarise_errors(load_errors(errors, variant, phase == "between")))
                for phase in ("at", "between")
            }
            for name, variant in VARIANTS.items()
        }
        (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

        save(plot_velocity_weights(errors), "velocity_weight.png")
        for name in ("1H", "1H_O", "2H", "2H_O"):
            shutil.copy(errors / f"{name}.npy", RESULTS / "errors")

    combined = load_errors(RESULTS / "errors")
    save(plot_error_distribution(combined), "error_distribution.png")
    save(plot_error_by_gap(combined), "error_by_time_off_camera.png")

    # First-half moments whose total error is closest to each percentile.
    totals = np.load(RESULTS / "errors" / "1H.npy").sum(axis=1)[30:-30]
    positions = interpolate_tracks(tracks)
    for percentile in (25, 50, 75, 95):
        step = 30 + int(np.argmin(np.abs(totals - np.percentile(totals, percentile))))
        title = f"{percentile}th percentile of total error"
        ax = plot_frame(positions, tracks.visible, step, data, ("Home", "Away"), title)
        save(ax, f"{percentile}Perc.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("home", type=Path)
    parser.add_argument("away", type=Path)
    args = parser.parse_args()
    main(args.home, args.away)
