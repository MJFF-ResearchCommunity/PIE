"""Numerical safeguards for scanner signal, occupancy and fit diagnostics."""
import numpy as np
import pytest

from pie.imaging.freewater_scanners import (
    baseline_cv, heldout_error, relaxation_fraction, shell_holdout, signal_prediction,
    visit_diagnostics,
)
from pie.imaging.nigral_sampling import interior_mask
from pie.imaging.robust_water import (
    anisotropy_penalty, fit_regularized_water, fit_robust_water, water_design,
)


def sample():
    b = np.tile([0, *([1000, 2000] * 8)], 5)
    v = np.random.default_rng(100).normal(size=(3, len(b)))
    v /= np.linalg.norm(v, axis=0)
    v[:, b == 0] = 0
    d = np.array([[.72, .1, -.05], [.1, .60, .08], [-.05, .08, 1.14]])
    y = 770 * (.71 * np.exp(-b * (v * (d @ v)).sum(0) / 1000.) + .29 * np.exp(-.003 * b))
    return b, v, y


def test_baseline_requires_true_zero_and_uses_sample_sd():
    cv = baseline_cv([[10, 99, 12, 14], [0, 99, 0, 0], [2, 99, np.nan, 3]], [0, 1000, 0, 0])
    assert cv[0] == pytest.approx(2/12)
    assert np.isnan(cv[1:]).all()
    with pytest.raises(ValueError):
        baseline_cv([[10, 10, 10]], [0, 0, 5])


def test_relaxation_timing_units_and_no_contrast():
    assert relaxation_fraction(.08, 3., t1=(2, 2), t2=(.1, .1)) == pytest.approx(.2)
    assert relaxation_fraction(.10, 3.) > relaxation_fraction(.07, 3.)
    with pytest.raises(ValueError):
        relaxation_fraction(70, 3.)


@pytest.mark.parametrize("bad", [[[31, 64]], [[57, 56]], [[52, 65]], [[48., 56.]], [40, 64]])
def test_occupancy_is_nested_integer_support(bad):
    with pytest.raises(ValueError):
        interior_mask(bad)


def test_occupancy_cutoffs():
    np.testing.assert_array_equal(interior_mask([[47, 64], [48, 55], [48, 56], [64, 64]]),
                                  [False, False, True, True])


def test_penalty_matches_frobenius_norm_in_any_frame():
    p = anisotropy_penalty(80, .05)
    q, _ = np.linalg.qr(np.random.default_rng(54).normal(size=(3, 3)))
    eigen = np.diag([.3, .7, 1.3])
    for d in (eigen, q @ eigen @ q.T):
        x = np.r_[20., 1., np.diag(d), d[0, 1], d[0, 2], d[1, 2]]
        assert np.sum((p @ x)**2) == pytest.approx(.1 * np.sum((eigen - np.eye(3)*2.3/3)**2))
    np.testing.assert_array_equal(anisotropy_penalty(80, .1), anisotropy_penalty(80, .8))


@pytest.mark.parametrize("n,cv", [(0, .1), (True, .1), (30, -.1), (30, np.inf), (30, np.nan)])
def test_invalid_penalty(n, cv):
    with pytest.raises(ValueError):
        anisotropy_penalty(n, cv)


def test_zero_penalty_parity_and_prediction_units():
    b, v, y = sample()
    signal = np.stack((y, y * 1.7))
    linear = fit_robust_water(signal, b, v, loss="linear")
    fit = fit_regularized_water(signal, b, v, baseline_cv=0.)
    np.testing.assert_array_equal(fit["f"], linear["f"])
    np.testing.assert_allclose(fit["f"], .29, atol=1e-7)
    _, _, design, water = water_design(b, v)
    np.testing.assert_allclose(signal_prediction(fit, design, water), signal, rtol=1e-7)


def test_rejected_solutions_are_never_clipped():
    b, v, y = sample()
    bad = .8 * np.exp(-b * (np.array([-.2, .7, .9]) @ (v**2)) / 1000) + .2*np.exp(-.003*b)
    signal = np.stack((bad, y, y))
    signal[1, 5] = 0
    result = fit_regularized_water(signal, b, v, baseline_cv=.02)
    assert result["reason"].tolist() == ["tensor", "input", "physical"]
    assert result["raw_min_eigenvalue"][0] < -1e-12
    assert np.isnan(result["tissue_elements"][:2]).all() and np.isnan(result["f"][:2]).all()


def test_prediction_withholds_interleaved_directions_and_does_not_leak():
    b, v, y = sample()
    held = shell_holdout(b)
    assert not held[b == 0].any()
    for shell in (1000, 2000):
        np.testing.assert_array_equal(np.where(held[b == shell])[0], np.arange(4, 40, 5))
    original = heldout_error(y[None], b, v, cv=0.)
    assert original["common"] == 1 and original["linear_rmse"] < 1e-7
    y[held] += 77
    shifted = heldout_error(y[None], b, v, cv=0.)
    assert shifted["linear_rmse"] == pytest.approx(.1, abs=1e-7)
    assert shifted["change"] == 0.


def test_no_fallback_when_interior_insufficient_on_one_side():
    b, v, y = sample()
    counts = [[48, 56]] * 5 + [[32, 48]] * 3
    result = visit_diagnostics(np.tile(y, (8, 1)), b, v, [1]*4 + [2]*4, counts)
    assert result["metrics"]["baseline_change"] == 0.
    assert result["transitions"]["both"] == 8
    for item in result["fits"].values():
        assert item["full"]["mean"] == pytest.approx(.29, abs=1e-5)
        assert item["interior"]["total"] == [4, 1]
        assert item["interior"]["mean"] is None


def test_saved_transform_uses_reference_to_moving_ras():
    import nibabel as nib
    from pie.imaging.nigral_transfer import resample_registered_t1

    x = np.arange(7*8*9, dtype=np.float32).reshape(7, 8, 9)
    img = nib.Nifti1Image(x, np.diag([-2., 1., 1., 1.]))
    mapping = np.eye(4)
    mapping[:3, 3] = [-2., 2., -1.]
    out = resample_registered_t1(img, img, mapping)
    np.testing.assert_array_equal(out.get_fdata()[:-1, :-2, 1:], x[1:, 2:, :-1])
    mapping[0, 0] = -1.
    with pytest.raises(ValueError):
        resample_registered_t1(img, img, mapping)


def test_occupancy_follows_returned_label_order():
    from pie.imaging.individual_nigra import PATCH
    from pie.imaging.nigral_sampling import ORIGIN, project_posterior

    patch = np.zeros(PATCH, np.uint8)
    patch[11:23, 10:22, 4:10] = 11
    patch[53:65, 12:24, 4:10] = 12
    grid = np.diag([-2/3, 2/3, 2., 1.])
    local = grid.copy()
    local[:3, 3] = grid[:3, :3] @ (ORIGIN + np.array([0., .5, 0.]))
    labels, qc = project_posterior(patch, grid, PATCH, local, np.eye(4), occupancy=True)
    full, _ = project_posterior(patch, grid, PATCH, local, np.eye(4))
    np.testing.assert_array_equal(labels, full)
    positions = np.argwhere(labels > 0)
    expected = np.full((len(positions), 2), 64)
    expected[positions[:, 1] == np.where(positions[:, 0] < 35, 9, 11)] = 32
    expected[positions[:, 1] == np.where(positions[:, 0] < 35, 15, 17), 0] = 32
    np.testing.assert_array_equal(qc["occupancy"], expected)


def test_legacy_missing_placement_requires_complete_correction_record():
    from pie.imaging.freewater_scanners import unavailable_reason

    old = dict(digest="hash", key="visit", te=.1, tr=3., motion=.4, placed=np.array(False),
               b=np.zeros(3), v=np.zeros((3, 3)))
    assert unavailable_reason(old) == "placement"
    assert unavailable_reason(dict(old, issue="placement")) == "placement"
    acq = dict(key="visit", te=.1, tr=3., placed=False, issue="acquisition")
    assert unavailable_reason(acq) == "acquisition"
    for bad in (dict(old, issue="acquisition"), dict(old, signals=[]), dict(old, placed=True),
                {k: v for k, v in old.items() if k != "digest"}, dict(acq, issue="placement")):
        with pytest.raises(ValueError):
            unavailable_reason(bad)
