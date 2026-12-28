import json
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from statsmodels.tsa.arima.model import ARIMA

matplotlib.use("Agg")

TESTS = Path(__file__).parent
ROOT = TESTS.parent
sys.path[:0] = [str(TESTS), str(TESTS / "legacy")]


@pytest.fixture(scope="session")
def legacy_models():
    """The oracle's models, built without going through the package."""
    path = ROOT / "src" / "football_tracking_interpolation" / "data" / "arma_params.json"
    params = json.loads(path.read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tuple(
            ARIMA(np.zeros(20), exog=np.arange(20.0), order=(10, 0, 1), trend="c").smooth(
                params[axis]
            )
            for axis in "xy"
        )


@pytest.fixture(scope="session")
def models():
    from football_tracking_interpolation.models import load_models

    return load_models()
