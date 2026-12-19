"""Synthetic regression tests for a negative volume after residual amplification."""
import numpy as np
import pandas as pd
import pytest

from pie.imaging.combat_diagnostics import combat_terms
from pie.imaging.harmonize import combat, combat_apply
from pie.imaging.volume_combat import fit_volume_combat


def small_variance_site():
    rng = np.random.default_rng(628)
    cols = [f"v{j}" for j in range(20)]
    sites = ["tight", "wide", "other"]
    data = 100 + rng.normal(size=(12, 3, len(cols))) * np.array([1, 15, 10])[None, :, None]
    frame = pd.DataFrame(data.reshape(-1, len(cols)), columns=cols)
    frame["scanner"] = np.tile(sites, 12)
    frame["sub"] = np.repeat(np.arange(12), 3)
    new = frame.iloc[[0]].assign(sub=100, v0=50.)
    return frame, new, cols


def test_residual_amplification_can_cross_zero():
    frame, new, cols = small_variance_site()
    _, model = combat(frame, cols, "scanner", nonlinear=())
    terms = combat_terms(model, new)
    assert terms.after_location[0, 0] > 0
    assert terms.multiplier[0, 0] > 1
    bound = terms.center * (1 - 1 / terms.multiplier)
    assert terms.after_location[0, 0] < bound[0, 0]
    assert terms.adjusted[0, 0] < 0
    np.testing.assert_allclose(terms.adjusted, combat_apply(model, new)[cols])
    for mode in ("location", "location_scale", "paired_location"):
        valid = fit_volume_combat(frame, cols, mode=mode).apply(new)[cols]
        assert np.isfinite(valid).all().all() and (valid > 0).all().all()


@pytest.mark.parametrize("mode", ["paired_location", "location", "location_scale"])
def test_units_and_feature_order(mode):
    frame, new, cols = small_variance_site()
    ref = fit_volume_combat(frame, cols, mode=mode).apply(new)[cols]
    units = np.linspace(.001, 1, len(cols))
    frame[cols] *= units
    new[cols] *= units
    rescaled = fit_volume_combat(frame, cols[::-1], mode=mode).apply(new)[cols]
    np.testing.assert_allclose(ref, rescaled / units, rtol=1e-10)
