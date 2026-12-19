"""Clinical review software checks on generated image arrays and dummy subjects."""
import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from pie.imaging.motion_calibration import (
    SLICE_FEATURES, calibrate_review, fit_slice_review, slice_motion_features, slice_set_features,
)


def test_order_bound_ties_small_sample_and_protocol_guards():
    c = calibrate_review(np.arange(60.), range(60), protocol="2D-v1")
    assert c.rank == 59 and c.cutoff == 58
    assert c.violation_bound <= .05 < binom.sf(57, 60, .9)
    assert c.apply([58., 59.], ["a", "a"], protocol="2D-v1").tolist() == [False, True]
    with pytest.raises(ValueError, match="few"):
        calibrate_review(np.arange(28.), range(28), protocol="2D")
    assert calibrate_review(np.arange(29.), range(29), protocol="2D").rank == 29
    for keys in ([4], ["04", "5"]):
        with pytest.raises(ValueError, match="evaluation"):
            c.apply(np.ones(len(keys)), keys, protocol="2D-v1")
    with pytest.raises(ValueError, match="protocol"):
        c.apply([1], ["test"], protocol="3D")
    with pytest.raises(ValueError, match="unique"):
        calibrate_review(np.arange(60), range(60), protocol="x", fitted_people=["0"])
    with pytest.raises(ValueError):
        calibrate_review(np.zeros(60), ["constant"] * 60, protocol="x")
    with pytest.raises(ValueError):
        calibrate_review(np.full(60, np.inf), range(60), protocol="x")


def test_slice_invariance_and_singleton(tmp_path):
    y = np.random.default_rng(123).uniform(.4, .9, (64, 70)).astype("f")
    a = nib.Nifti1Image(y, np.diag([.4, .6, 1, 1]))
    b = nib.Nifti1Image(y.T[::-1, :, None].copy(), np.diag([.6, .4, 7, 1]))
    x, h = slice_motion_features(a)
    v, _ = slice_motion_features(b)
    assert x == pytest.approx(v, abs=1.e-7)
    path = tmp_path / "one.nii.gz"
    nib.save(a, path)
    features, digests = slice_set_features([path])
    assert set(features) == set(SLICE_FEATURES) and digests == (h,)
    assert all(features[k] == 0 for k in features if k.startswith("iqr_"))
    with pytest.raises(ValueError, match="Duplicate"):
        slice_set_features([path, path])
    for invalid in [np.zeros((65, 65)), np.ones((64, 64, 2)), np.full((64, 64), np.nan)]:
        with pytest.raises(ValueError):
            slice_motion_features(nib.Nifti1Image(invalid, np.eye(4)))


def test_no_identifiers_in_fit_or_reused_references():
    rng = np.random.default_rng(53)
    d = pd.DataFrame(rng.normal(size=(130, len(SLICE_FEATURES))), columns=SLICE_FEATURES)
    train = np.repeat(np.arange(30), 2)
    labels = np.tile([0, 1], 30)
    score = fit_slice_review(d.iloc[:60], train, labels, protocol="demo")
    with pytest.raises(ValueError):
        fit_slice_review(d.iloc[:60].assign(role=labels), train, labels, protocol="demo")
    with pytest.raises(ValueError):
        fit_slice_review(d.iloc[:60], train, np.zeros(60), protocol="demo")
    with pytest.raises(ValueError):
        score.calibrate(d.iloc[:60], range(60))
    cutoff = score.calibrate(d.iloc[60:120], range(30, 90))
    s = score.score(d.iloc[120:], range(90, 100), protocol="demo")
    assert cutoff.apply(s, range(90, 100), protocol="demo").shape == (10,)
    with pytest.raises(ValueError):
        cutoff.apply(s, range(10), protocol="demo")
    with pytest.raises(ValueError):
        score.score(d.iloc[120:], range(90, 100), protocol="new")
