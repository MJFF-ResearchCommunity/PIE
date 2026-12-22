import nibabel as nib
import numpy as np
import pytest

from pie.imaging.nigral_agreement import compare_placements, placement_stability, scanner_agreement
from pie.imaging.nigral_sampling import verify_mm_grid


def test_same_fractions_and_constant_bias_are_distinct():
    fractions = np.arange(1, 11) / 20.
    x = np.column_stack((fractions, fractions))
    same = scanner_agreement(x)
    assert same["passed"] and same["icc_a1"] == pytest.approx(1)
    x[:, 1] += .04
    bias = scanner_agreement(x)
    assert bias["bias"] == pytest.approx(4.)
    assert bias["icc_a1"] < 1 and not bias["passed"]
    assert bias["median"] == pytest.approx(4.)
    assert bias["ci"] == pytest.approx([4., 4.])


def test_two_way_absolute_icc_and_paired_limits():
    a = np.array([[.04, .10], [.11, .14], [.12, .15], [.24, .21], [.26, .31]])
    # Closed form for two systems with unbiased within-column covariance.
    var = np.cov(a.T)
    denom = var.trace() + (a[:, 1] - a[:, 0]).mean()**2 - np.diff(a).var(ddof=1) / len(a)
    stats = scanner_agreement(a)
    assert stats["icc_a1"] == pytest.approx(2 * var[0, 1] / denom)
    diff = 100 * np.diff(a).ravel()
    expected = diff.mean() + np.array([-1., 1.]) * 1.96 * diff.std(ddof=1)
    assert stats["limits"] == pytest.approx(expected)
    assert stats["finite_draws"] >= 9500
    assert stats == scanner_agreement(a)


def test_incomplete_or_undefined_does_not_pass():
    x = np.array([[.1, np.nan], [.2, .2], [.3, .3]])
    r = scanner_agreement(x)
    assert not r["passed"] and r["complete"] == 2 and r["median"] == 0.
    assert r["icc_a1"] is None
    x[2] = np.nan
    r = scanner_agreement(x)
    assert not r["passed"] and r["median"] == 0 and r["ci"] is None
    x[:] = np.nan
    assert scanner_agreement(x)["median"] is None
    x[:] = 1.01
    with pytest.raises(ValueError):
        scanner_agreement(x)
    assert not placement_stability([[1, 1], [np.nan, np.nan]])["passed"]
    with pytest.raises(ValueError):
        placement_stability([[1, 1], [1, np.nan]])


def test_scanner_panel_preserves_rejected_sides_and_common_support():
    def success(f):
        return dict(value=f, valid=[5, 5], total=[5, 5], reasons={"physical": 10}, issue="")
    lost = dict(value=None, valid=[3, 5], total=[5, 5],
                reasons={"physical": 8, "tensor": 2}, issue="coverage")
    rows = [dict(individual=success(.10), t2_guided=success(.11)) for _ in range(8)]
    rows[0]["individual"] = lost
    rows[3]["t2_guided"] = dict(value=None, issue="placement")
    rows[5]["individual"] = success(.12)
    r = compare_placements(rows, np.ones((4, 2)))
    assert not r["passed"] and r["stability"]["passed"]
    assert r["individual"]["coverage"]["one_side_failed"] == 1
    assert r["individual"]["usable"] == [3, 4]
    assert r["t2_guided"]["usable"] == [4, 3]
    assert r["matched_change"]["complete"] == 2
    assert r["matched_change"]["median"] == pytest.approx(1.)
    rows[0]["individual"]["value"] = .1
    with pytest.raises(ValueError):
        compare_placements(rows, np.ones((4, 2)))


def test_unknown_derived_units_require_verified_source_grid():
    a = nib.Nifti1Image(np.zeros((2, 3, 4, 2)), np.eye(4))
    b = nib.Nifti1Image(np.zeros((2, 3, 4)), np.eye(4))
    raw, structural = nib.Nifti1Image(a.dataobj, a.affine), nib.Nifti1Image(b.dataobj, b.affine)
    gradients = [0, 1000], np.array([[0, 1], [0, 0], [0, 0]])
    with pytest.raises(ValueError, match="millimeters"):
        verify_mm_grid(raw, a, b, structural, *gradients)
    for image in (raw, structural):
        image.header.set_xyzt_units("mm")
    verify_mm_grid(raw, a, b, structural, *gradients)
    b.header.set_xyzt_units("meter")
    with pytest.raises(ValueError, match="Conflicting"):
        verify_mm_grid(raw, a, b, structural, *gradients)
    b.header.set_xyzt_units("unknown")
    b.affine[0, 3] = .5
    with pytest.raises(ValueError, match="source grid"):
        verify_mm_grid(raw, a, b, structural, *gradients)
