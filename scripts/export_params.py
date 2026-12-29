"""Refit the pickled models and export their parameters to the package data file.

Needs the ``dev`` extra (joblib). Run from anywhere:

    python scripts/export_params.py
"""

import argparse
import json
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "src/football_tracking_interpolation/data/arma_params.json"


def export(output: Path) -> None:
    """Fit ``models/Model_{x,y}.pkl`` and write the fitted parameters to ``output``."""
    payload = {"order": [10, 0, 1], "trend": "c"}
    for axis in ("x", "y"):
        # Unpickling runs arbitrary code: only load the model files shipped in this repository.
        model = joblib.load(ROOT / "models" / f"Model_{axis}.pkl")
        payload[axis] = [float(value) for value in model.fit().params]
    output.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    export(parser.parse_args().output)
