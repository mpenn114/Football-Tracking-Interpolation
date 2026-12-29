"""Pre-trained ARMAX(10, 1) models for player x and y coordinates."""

import json
from importlib import resources

import numpy as np
from statsmodels.tsa.arima.model import ARIMA, ARIMAResults


def load_models() -> tuple[ARIMAResults, ARIMAResults]:
    """Return the ``(x, y)`` coordinate models built from the packaged parameters.

    The data passed to ``ARIMA`` is a placeholder: the results are only ever
    re-applied to new series, so just the order and parameters matter.
    """
    source = resources.files("football_tracking_interpolation") / "data" / "arma_params.json"
    config = json.loads(source.read_text(encoding="utf-8"))
    x_results, y_results = (
        ARIMA(
            np.zeros(20),
            exog=np.arange(20.0),
            order=tuple(config["order"]),
            trend=config["trend"],
        ).smooth(config[axis])
        for axis in ("x", "y")
    )
    return x_results, y_results
