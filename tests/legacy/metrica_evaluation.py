"""Run the Neat_Code_1H.ipynb cells (v1, commit 812af04) with the v2 fixes applied.

The second-half notebook was a copy whose only differences worked around bugs fixed in v2.
"""

from pathlib import Path

import fixes
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).parent


def loader():
    """Return the fixed ``Load_Test_Data``."""
    namespace = {}
    source = (HERE / "Helper_Functions.py").read_text()
    exec(fixes.apply(source, fixes.LOADER), namespace)
    return namespace["Load_Test_Data"]


def run_cell(namespace, index, changes=()):
    path = HERE / "cells" / f"1H_{index:02d}.py"
    exec(compile(fixes.apply(path.read_text(), changes), str(path), "exec"), namespace)


def run(half, results_x, results_y):
    """Execute one half in the current directory and return the cell namespace.

    The cwd must hold the two Sample_Game_1 CSVs; the .npy outputs are written there.
    """
    namespace = {
        "np": np,
        "Load_Test_Data": lambda file, load=loader(): load(file, half),
        "gaussian_filter": gaussian_filter,
        "linear_sum_assignment": linear_sum_assignment,
        "tqdm": lambda iterable: iterable,
        "results_x": results_x,
        "results_y": results_y,
    }
    # load, parameters, filter, tracking, smoothing, weight sweep, in-phase, out-of-phase
    for index in (3, 7, 9, 11, 13, 15, 17, 19):
        changes = {11: fixes.METRICA_TRACKING, 19: fixes.METRICA_OUT_OF_PHASE}.get(index, ())
        run_cell(namespace, index, changes)
    return namespace
