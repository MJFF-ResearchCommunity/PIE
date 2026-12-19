"""Known synthetic panels, independent folds and an external implementation."""
import contextlib
import io

import numpy as np
import pandas as pd
import pytest

from pie.imaging.combat_diagnostics import combat_terms
from pie.imaging.harmonize import combat, combat_apply
from pie.imaging.volume_combat import fit_volume_combat, paired_log_shifts


def panel():
    rng = np.random.default_rng(324)
    names = [f"f{i}" for i in range(16)]
    x = (rng.normal(7, .25, (10, 1, 16)) + rng.normal(0, .12, (1, 3, 16))
         + rng.normal(0, .04, (10, 3, 16)))
    df = pd.DataFrame(np.exp(x.reshape(-1, 16)), columns=names)
    return df.assign(sub=np.repeat(np.arange(10), 3), scanner=np.tile(["B", "A", "C"], 10),
                     age=np.repeat(np.arange(10) + 23, 3), sex=1), names


@pytest.mark.parametrize("mode", ["location_scale", "location", "paired_location"])
def test_held_out_and_reference(mode):
    from neuroCombat import neuroCombat
    d, cols = panel()
    train = d.iloc[:24].sample(frac=1, random_state=13)
    test = d.iloc[24:].copy()
    original = test.copy()
    fit = fit_volume_combat(train, cols, mode=mode)
    out = fit.apply(test)
    pd.testing.assert_frame_equal(original, test)
    np.testing.assert_allclose(out[cols].iloc[-1], fit.apply(test.iloc[[-1]])[cols].iloc[0])
    assert (out[cols] > 0).all().all()
    with pytest.raises(ValueError, match="overlap"):
        fit.apply(train)
    with pytest.raises(ValueError, match="scanner"):
        fit.apply(test.assign(scanner="unknown"))
    # Match a separately implemented log-domain fit including participant
    # fixed effects in the balanced case. Use new IDs for a transform check.
    cov = train[["scanner", "sub"]].copy()
    cov["sub"] = cov["sub"].astype(str)
    paired = mode == "paired_location"
    with contextlib.redirect_stdout(io.StringIO()):
        ref = neuroCombat(np.log(train[cols].to_numpy()).T,
                          cov if paired else cov[["scanner"]], "scanner",
                          categorical_cols=["sub"] if paired else [],
                          mean_only=mode != "location_scale")
    check = fit.apply(train.assign(sub=train["sub"] + 100))
    np.testing.assert_allclose(np.log(check[cols]), ref["data"].T, rtol=0, atol=2e-9)


def test_covariate_ranges_no_clipping_or_training_leakage():
    d, cols = panel()
    fit = fit_volume_combat(d.iloc[:24], cols, mode="location_scale", covariates=["age", "sex"])
    assert fit.dropped_constants == ("sex",)
    assert fit.outside_training_range(d.iloc[24:]).all()
    test = d.iloc[[24]]
    before = fit.apply(test)
    after = fit.apply(pd.concat([test, d.iloc[[28]].assign(age=99)]))
    np.testing.assert_allclose(before[cols].iloc[0], after[cols].iloc[0])
    _, raw = combat(d.iloc[:24], cols, "scanner", ["age"], nonlinear=())
    terms = combat_terms(raw, test)
    np.testing.assert_allclose(terms.adjusted, combat_apply(raw, test)[cols], rtol=1e-10)


def test_paired_invariance_and_balance():
    d, cols = panel()
    x = d[cols].to_numpy().reshape(10, 3, -1)
    # Scaling a whole person's feature leaves each within-person log contrast intact.
    np.testing.assert_allclose(paired_log_shifts(x), paired_log_shifts(
        x * np.arange(1, 11)[:, None, None]), atol=1e-12)
    for bad in [d.iloc[1:], pd.concat([d, d.iloc[:1]]), d.assign(f0=-1),
                d.assign(f0=np.nan), d.assign(f0=0), d.assign(scanner="only"),
                d.assign(f0=1), d.assign(sub=None)]:
        with pytest.raises(ValueError):
            fit_volume_combat(bad, cols, mode="paired_location")
    fit = fit_volume_combat(d.iloc[:24], cols, mode="paired_location")
    with pytest.raises(ValueError):
        fit.apply(d.iloc[[26]].assign(f0=0))
    with pytest.raises(ValueError):
        fit_volume_combat(d, cols, mode="paired_location", covariates=["age"])
    with pytest.raises(ValueError):
        fit_volume_combat(d, cols, mode="location", covariates=["f0"])


def test_fail_closed_on_numerical_range():
    d, cols = panel()
    fit = fit_volume_combat(d.iloc[:24], cols, mode="location_scale", covariates=["age"])
    with pytest.raises(FloatingPointError):
        fit.apply(d.iloc[[26]].assign(age=1e10))
