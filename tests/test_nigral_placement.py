"""Anatomical selectors and local rigid and phase-axis registration controls."""
import nibabel as nib
import numpy as np
import pytest
from nibabel.affines import apply_affine

from pie.imaging.epi_motion import StaticField
from pie.imaging.nigral_phase import align_phase, distorted_points, posterior_centers
from pie.imaging.nigral_placement import local_translation, posterior_core
from pie.imaging.nigral_reference import paired_geometry
from pie.imaging.nigral_sampling import ORIGIN, PATCH

I = np.eye(4)
META = dict(PhaseEncodingDirection="j", TotalReadoutTime=.055)


def anatomy():
    patch = np.zeros(PATCH, dtype=np.uint8)
    patch[11:24, 11:27, 4:11] = 11
    patch[55:68, 11:27, 4:11] = 12
    source = np.diag([-2/3, 2/3, 2., 1.])
    local = source.copy()
    local[:3, 3] = apply_affine(source, ORIGIN)
    return patch, source, local


def test_offset_sign_and_normalization_with_nonzero_photometric_bias():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(20, 18, 16))
    t = x[6:16, 3:13, 5:13] * 41 + 234
    delta, before, after = local_translation(t, x)
    np.testing.assert_array_equal(delta, [1, -1, 1])
    assert after == pytest.approx(1., abs=1.e-10) and before < after
    for bad in (x*0, x[:-1], x*np.nan):
        with pytest.raises(ValueError):
            local_translation(t, bad)


def test_local_correlation_rejects_ambiguous_peak():
    t = np.arange(6**3).reshape(6, 6, 6).astype(float)
    with pytest.raises(ValueError, match="ambiguous"):
        local_translation(t, np.concatenate([t, t], axis=0))


def test_equal_volume_core_is_nested_and_requires_both_sides():
    p, source, target = anatomy()
    args = p, source, PATCH, target, I
    masks, _ = posterior_core(*args)
    for code in (101, 102):
        assert (masks["fixed"] == code).sum() == (masks["core"] == code).sum() == 108
        assert (masks["full"][masks["core"] == code] == code).all()
    empty, _ = posterior_core(*args, volume_mm3=2000.)
    assert not empty["core"].any() and not empty["fixed"].any()
    with pytest.raises(ValueError, match="coverage"):
        posterior_core(*args, brain=np.zeros_like(p, dtype=bool))
    with pytest.raises(ValueError):
        posterior_core(*args, sigma_mm=0.)


def test_centers_preserve_left_right_and_transform_direction():
    p, source, _ = anatomy()
    centers = posterior_centers(p, source, I)
    tx = I.copy()
    tx[:3, 3] = [1, -5, 11]
    assert centers[0, 0] < centers[1, 0]
    np.testing.assert_allclose(posterior_centers(p, source, tx), centers+tx[:3, 3])
    with pytest.raises(ValueError):
        posterior_centers(p[::-1], source, tx)


def test_paired_core_keeps_failures_in_denominator():
    good = [dict(voxels=12, containment=.80)] * 2
    bad = [dict(voxels=12, containment=.64)] * 2
    a = dict(fixed=bad, core=good)
    b = dict(fixed=good, core=None)
    r = paired_geometry([[a, a], [b, a], [b, b]], baseline="fixed", comparator="core")
    assert r["core"]["sufficient_size"] == 1
    assert r["change_pp"]["complete"] == 1 and r["change_pp"]["planned"] == 3
    assert r["change_pp"]["median"] == pytest.approx(16.)
    assert r["gained"] == r["lost"] == 1


def test_phase_translation_follows_either_contrast_polarity():
    rng = np.random.default_rng(20261221)
    x = rng.normal(size=(48, 48, 48)).astype(np.float32)
    a = np.diag([-2., 2., 2., 1.])
    c = apply_affine(a, np.array([[27, 24, 24], [21, 24, 24]]))
    y = nib.Nifti1Image(-np.roll(x, 2, axis=1), a)
    ref = nib.Nifti1Image(x, a)
    tx, report = align_phase(y, ref, I, c, META)
    assert report["offset_mm"] == 4. and not report["at_limit"]
    np.testing.assert_allclose(apply_affine(np.linalg.inv(tx), c), c+[0., 4., 0.])
    with pytest.raises(ValueError):
        align_phase(y, ref, I, c, {})
    with pytest.raises(ValueError, match="outside"):
        align_phase(y, ref, I, c*0., META)


def test_field_reference_is_in_mm_and_rejects_outside_points():
    a = np.diag([-2., 3., 4., 1.])
    f = StaticField.from_hz(np.ones((10, 9, 8))/.055, a, META)
    points = np.array([[-4, 3, 8], [-6, 6, 12]])
    np.testing.assert_allclose(distorted_points(f, points), points+[0., 3., 0.])
    with pytest.raises(ValueError):
        distorted_points(f, points+[0., 18., 0.])
