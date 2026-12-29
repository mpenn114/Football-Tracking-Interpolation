import warnings

import numpy as np
import pytest
from conftest import ROOT


def test_load_models_matches_oracle(models, legacy_models):
    for model, expected in zip(models, legacy_models, strict=True):
        np.testing.assert_array_equal(model.params, expected.params)
        np.testing.assert_array_equal(model.fittedvalues, expected.fittedvalues)


@pytest.mark.slow
@pytest.mark.parametrize("axis", ("x", "y"))
def test_packaged_parameters_match_pickled_model(axis, models):
    joblib = pytest.importorskip("joblib")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = joblib.load(ROOT / "models" / f"Model_{axis}.pkl").fit()
    packaged = models["xy".index(axis)]
    np.testing.assert_allclose(packaged.params, fitted.params, rtol=1e-3)
