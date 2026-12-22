"""Physical EPI sampling, signed transforms, single-pass intensity and motion controls."""
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pie.imaging.epi_motion import StaticField, common_baseline_cv, correct_static_series, motion_summary
from pie.imaging.water_support import score_visit

META = dict(PhaseEncodingDirection="j", TotalReadoutTime=.05)


def test_exact_identity_preserves_all_oblique_boundary_samples():
    shape = (72, 74, 60)
    affine = np.eye(4)
    affine[:3, :3] = Rotation.from_euler("xyz", [6, 0, -9], degrees=True).as_matrix() * 2.
    affine[:3, 3] = -affine[:3, :3] @ ((np.array(shape)-1)/2)
    raw = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1
    field = StaticField.from_hz(np.zeros(shape), affine, META)
    result, valid = field.sample(raw, fixed_to_moving=np.eye(4))
    assert valid.all()
    np.testing.assert_array_equal(result, raw)
    shift = np.eye(4)
    shift[:3, 3] = -.01 * affine[:3, 0]
    assert not field.sample(raw, fixed_to_moving=shift)[1][0].any()


def test_phase_displacement_is_evaluated_at_moving_coordinate_and_modulates_once():
    x, y, _ = np.indices((13, 17, 11), dtype=float)
    field = StaticField.from_hz((.2*x + .1*y)/.05, np.eye(4), META)
    tx = np.eye(4)
    tx[0, 3] = 1.25
    out, valid = field.sample(y, fixed_to_moving=tx)
    np.testing.assert_allclose(out[valid], (1.1*(y + .2*(x+1.25) + .1*y))[valid], atol=4.e-6)
    assert valid.sum() > 1000 and not valid[-1].any() and not out[~valid].any()


def test_polarity_readout_and_folds_are_explicit():
    _, y, _ = np.indices((8, 9, 10), dtype=float)
    for sign, code in ((1, "j"), (-1, "j-")):
        f = StaticField.from_hz(np.full_like(y, 20), np.eye(4), dict(META, PhaseEncodingDirection=code))
        out, good = f.sample(y)
        np.testing.assert_array_equal(out[good], y[good]+sign)
        assert good.sum() == 8*8*10
    fold = StaticField.from_hz(-30*y, np.eye(4), META)
    out, good = fold.sample(y)
    assert not good.any() and not out.any()
    for bad in ({}, dict(META, TotalReadoutTime=0)):
        with pytest.raises(ValueError):
            StaticField.from_hz(y, np.eye(4), bad)
    with pytest.raises(ValueError):
        fold.sample(y, fixed_to_moving=np.diag([-1., 1., 1., 1.]))


def test_corrected_input_wrong_reference_and_grid_mismatch_stop_before_registration():
    a = np.arange(12**3, dtype=float).reshape(12, 12, 12)
    image = nib.Nifti1Image(np.stack([a]*3, axis=3), np.eye(4))
    field = StaticField.from_hz(a*0, np.eye(4), META)
    args = image, [0., 700., 0.], np.eye(3)*[0., 1., 0.], field
    options = dict(raw_is_uncorrected=True, last_b0_check=-a, mask=a > 0)
    with pytest.raises(ValueError, match="original"):
        correct_static_series(*args, **dict(options, raw_is_uncorrected=False))
    with pytest.raises(ValueError, match="reproduce"):
        correct_static_series(*args, **options)
    image.affine[0, 3] += .5
    with pytest.raises(ValueError, match="Misaligned"):
        correct_static_series(*args, **options)


def test_support_excludes_same_voxels_and_retains_coverage_failure():
    roi = np.ones((10, 10, 3), bool)
    x = np.ones((*roi.shape, 4))
    y = x.copy()
    y[0, 0, 0] = 0
    x[0, 0, 0, 1] = 99
    scores = common_baseline_cv(dict(a=x, b=y), roi, roi)
    assert scores == dict(coverage=299/300, cv=dict(a=0., b=0.))
    weak = roi.copy()
    weak[0] = False
    assert common_baseline_cv(dict(a=x, b=y), roi, weak)["cv"] == dict(a=None, b=None)
    with pytest.raises(ValueError):
        common_baseline_cv(dict(a=x, b=y[..., 1:]), roi, roi)


def test_subsetting_preserves_original_baseline_frames_and_direction_order():
    schedule = np.r_[0., 700., 2800., [700.]*14, 0., [1200.]*12, 0., [1200.]*3, 0.]
    idx = np.flatnonzero(schedule != 2800)
    b = schedule[idx]
    v = np.random.default_rng(912).normal(size=(3, len(b)))
    v /= np.linalg.norm(v, axis=0)
    v[:, b == 0] = 0.
    refs = np.tile(np.exp(np.flatnonzero(schedule == 0)*.002), (1000, 1))
    drift = np.exp((idx - np.flatnonzero(schedule == 0).mean()) * .002)
    y = drift * (.7*np.exp(-.0008*b) + .3*np.exp(-.003*b))
    args = np.tile(y, (6, 1)), b, v, [1, 1, 1, 2, 2, 2], refs, schedule
    result, _ = score_visit(*args, frame_indices=idx, benchmark=False)
    assert result["arms"]["full"]["control"]["mean"] == pytest.approx(.3, abs=1.e-5)
    duplicate = idx.copy()
    duplicate[1] = duplicate[2]
    for bad in (idx.astype(float), idx[::-1], idx+1, duplicate, idx[:-1]):
        with pytest.raises(ValueError, match="timeline"):
            score_visit(*args, frame_indices=bad, benchmark=False)


def test_motion_summary_counts_rotation_about_physical_points():
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    x = motion_summary([np.eye(4), m], [[0, 0, 0], [10, 0, 0]])
    assert x["rotation_deg"] == pytest.approx(90.)
    assert x["maximum_mm"] == pytest.approx(5*np.sqrt(2))
    assert x["displacement_mm"] == pytest.approx(x["maximum_mm"]/2)


def test_moving_analytic_phantom_recovers_geometry_and_fsl_rotations(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from validate_epi_phantom import challenge

    result = challenge()
    assert result["identity"] and result["passed"] and result["poses"] == 6
    assert result["median_mm"] < 1. and result["composed"] < result["field"] < result["raw"]
    assert result["max_gradient_difference"] < 1.e-6
