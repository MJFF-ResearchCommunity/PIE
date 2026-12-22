"""Independent numerical and intervention checks for diffusion coordinate transfer."""
from dataclasses import asdict

import nibabel as nib
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pie.imaging import dwi
from pie.imaging.coordinate_evidence import observed_summary, simulation_summary
from pie.imaging.coordinate_observations import (LocalSeries, background_scale, baseline_fluctuation,
                                                common_series, rank_association)
from pie.imaging.coordinate_transfer import (GradientFrames, axis_distances, classify, compare_frames,
                                             fsl_to_ras, predict_contrast, spatial_contrast,
                                             training_precision)
from pie.imaging.diffusion_trace import RigidFrame, recover_motion, rigid_angle
from pie.imaging.pose_phantom import PoseExperiment
from pie.imaging.regional_phantom import encoding
from pie.imaging.regional_signal import UnresolvedRegion
from validate_coordinate_transfer import run


@pytest.mark.parametrize("sign", [-1, 1])
def test_fsl_axes_and_ras_motion_are_consistent(sign):
    g = encoding()[1][:, -32:]
    grid = np.eye(4)
    native = Rotation.from_euler("xy", [.15, -.37]).as_matrix()
    grid[:3, :3] = native @ np.diag([2.*sign, 2., 3.])
    r = Rotation.from_euler("zy", [.4, .1]).as_matrix()
    to_reference = Rotation.from_euler("yx", [.15, .3]).as_matrix()
    corrected = np.array([dwi.rotate_bvec(v, grid, r) for v in g.T]).T
    frames = GradientFrames.from_native(g, corrected, grid, to_reference)
    flip = np.diag([-1., -1., 1.])
    expected = native @ np.diag([-1., 1., 1.]) @ g
    np.testing.assert_allclose(frames.scanner, expected, atol=1.e-12)
    np.testing.assert_allclose(frames.anatomy, to_reference @ flip @ r.T @ flip @ expected, atol=1.e-12)
    assert np.max(axis_distances(frames.scanner, flip @ r.T @ flip @ expected)) <= rigid_angle(r)+1.e-8
    np.testing.assert_allclose(axis_distances(g, -g), 0., atol=2.e-6)


def test_shear_and_bad_pose_must_fail():
    grid = np.eye(4)
    grid[0, 2] = .2
    with pytest.raises(ValueError, match="Sheared"):
        fsl_to_ras(np.eye(3), grid)
    with pytest.raises(ValueError, match="proper"):
        rigid_angle(np.diag([1., 1., -1.]))
    with pytest.raises(ValueError, match="unit"):
        fsl_to_ras(np.zeros((3, 9)), np.eye(4))
    with pytest.raises(ValueError):
        axis_distances(np.eye(3), np.eye(3)[:, :2])


def test_common_lattice_preserves_a_physical_linear_field_for_oblique_scans():
    shape = (7, 7, 5)
    indices = np.indices(shape).reshape(3, -1).T
    boxes = []
    for turn, shift in [(0., 0.), (.32, .55)]:
        a = np.eye(4)
        a[:3, :3] = Rotation.from_euler("x", turn).as_matrix() @ np.diag([2., 2., 2.])
        a[:3, 3] = -a[:3, :3] @ np.array([3., 3., 2.])+shift
        xyz = nib.affines.apply_affine(a, indices)
        boxes.append(LocalSeries(shape, a, np.c_[xyz, 3*xyz[:, 0]-xyz[:, 2]], np.ones(len(indices))))
    first, second = common_series(*boxes)
    assert 24 <= len(first) < len(indices)
    np.testing.assert_allclose(first, second, atol=1.e-11)
    swapped = common_series(*boxes[::-1])
    np.testing.assert_allclose(first, swapped[1], atol=1.e-11)
    with pytest.raises(UnresolvedRegion, match="outside_support"):
        common_series(boxes[0], LocalSeries(shape, a, boxes[1].data, np.zeros(len(indices))))
    shifted = a.copy()
    shifted[0, 3] += 25.
    with pytest.raises(UnresolvedRegion, match="overlap"):
        common_series(boxes[0], LocalSeries(shape, shifted, boxes[1].data, np.ones(len(indices))))


def test_weighted_prediction_agrees_with_unpenalized_intercept_regression():
    rng = np.random.default_rng(19)
    x, test, y = rng.normal(size=(43, 5)), rng.normal(size=(31, 5)), rng.normal(size=(11, 43))
    w = rng.uniform(.05, 1., len(x))
    design = np.c_[np.ones(len(x)), x]
    rhs = np.vstack((np.sqrt(w[:, None])*y.T, np.zeros((5, len(y)))))
    system = np.vstack((np.sqrt(w[:, None])*design, np.c_[np.zeros(5), .5*np.eye(5)]))
    params = np.linalg.lstsq(system, rhs, rcond=None)[0]
    prediction = np.c_[np.ones(len(test)), test] @ params
    expected = (prediction-prediction.mean(0)).T
    np.testing.assert_allclose(predict_contrast(x, test, y, w), expected, atol=1.e-11)
    np.testing.assert_allclose(predict_contrast(x, test, y+100., w), expected, atol=1.e-11)


def test_transfer_scoring_symmetry_no_turn_and_blank():
    exp = PoseExperiment(13)
    poses = exp.frames(0, True)
    pair = [exp._observation("anatomy", f, i) for i, f in enumerate(poses)]
    score = compare_frames(*pair)
    assert score["anatomy"] == pytest.approx(score["scanner"], abs=1.e-12)
    assert classify(score) == "unresolved"
    assert compare_frames(*pair[::-1]) == pytest.approx(score)
    signal = np.zeros((12, 32))
    assert classify(compare_frames((poses[0], signal), (poses[1], signal))) == "unresolved"
    with pytest.raises(ValueError):
        compare_frames((poses[0], signal), (poses[1], signal[:11]))


def test_permutation_changes_order_but_not_jointly_permuted_gradient_prediction():
    exp = PoseExperiment(82)
    poses = exp.frames(60, False)
    a, b = [exp._observation("anatomy", f, i) for i, f in enumerate(poses)]
    original = compare_frames(a, b)
    perm = exp.permutation
    revised = GradientFrames(poses[1].anatomy[:, perm], poses[1].scanner[:, perm])
    updated = compare_frames(a, (revised, b[1][:, perm]))
    for key in ("anatomy", "scanner"):
        assert original[key] == pytest.approx(updated[key], abs=1.e-12)
    assert not np.isclose(original["order"], updated["order"])


def test_independent_channels_and_constant_or_masked_data():
    rng = np.random.default_rng(199)
    raw = rng.normal(100., 3., size=(55, 60, 55))
    saved = raw.copy()
    level = background_scale(raw)
    assert 2.5 < level < 3.5
    raw[6:-6, :, :] *= 1.e4
    assert background_scale(raw) == level
    assert background_scale(np.zeros_like(raw)) is None
    assert background_scale(np.ones_like(raw)) is None
    baseline = saved[:50, 0, :5]
    assert baseline_fluctuation(baseline) == pytest.approx(baseline_fluctuation(20.*baseline))
    assert rank_association(np.arange(19), np.arange(19)) is None
    assert rank_association(np.arange(23), np.ones(23)) is None
    assert rank_association(np.arange(23), [None]*3+list(range(20))) == pytest.approx(1.)
    with pytest.raises(ValueError):
        spatial_contrast(np.ones((40, 32)), np.zeros((40, 5)))


def test_precision_and_classification_boundaries():
    assert classify(dict(anatomy=.06, scanner=.05, order=-1.)) == "unresolved"
    assert classify(dict(anatomy=.049, scanner=.01, order=-1.)) == "unresolved"
    assert classify(dict(anatomy=.05, scanner=.01, order=-1.)) == "anatomy"
    assert classify(dict(anatomy=.05, scanner=.09, order=.17)) == "order"
    noise, motion = [1., 1., 200.], [0., .5, 1.]
    np.testing.assert_allclose(training_precision(3, noise=noise, motion=motion), [1., .5, .01])
    for data in (dict(noise=[0., 1., 2.]), dict(motion=[1., 2.]), dict(motion=[0., -1., 0.])):
        with pytest.raises(ValueError):
            training_precision(3, **data)


def test_opt_in_trace_replays_and_rejects_wrong_rotation(monkeypatch):
    import SimpleITK as sitk
    import dipy.segment.mask

    monkeypatch.setattr(dipy.segment.mask, "median_otsu", lambda x, **kw: (x, np.ones_like(x, bool)))
    tx = sitk.Euler3DTransform()
    tx.SetCenter([2., 1., 2.])
    tx.SetTranslation([.25, -.1, 0.])
    tx.SetRotation(0., .05, -.1)
    monkeypatch.setattr(dwi, "_register_volume", lambda *args, **kw: tx)
    y = np.ones((4, 5, 6, 3), np.float32)
    b = np.array([0., 1000., 1500.])
    v = np.array([[0., 1., 0.], [0., 0., 0.], [0., 0., 1.]])
    sample = dict(data=y, bvals=b, bvecs=v, affine=np.eye(4))
    result = dwi.preprocess(sample, record_motion=True)
    plain = dwi.preprocess(sample)
    assert "motion_trace" not in plain and len(result["motion_trace"]) == 3
    for key in ("data", "bvecs", "b0"):
        np.testing.assert_array_equal(result[key], plain[key])
    assert result["motion_trace"][1] == RigidFrame.from_transform(tx)
    image = nib.Nifti1Image(y, np.eye(4))
    params = dict(mean_translation=result["motion_mm_mean"], max_rotation=result["rotation_deg_max"])
    trace, errors = recover_motion(image, np.arange(3), b, v, result["bvecs"], **params)
    assert tuple(trace) == result["motion_trace"] and max(errors.values()) <= 1.e-12
    assert asdict(trace[1])["center"] == [2., 1., 2.]
    with pytest.raises(ValueError, match="gradient differs"):
        recover_motion(image, np.arange(3), b, v, v, **params)
    with pytest.raises(ValueError, match="summary differs"):
        recover_motion(image, np.arange(3), b, v, result["bvecs"], **dict(params, mean_translation=0.))
    with pytest.raises(ValueError, match="bool"):
        dwi.preprocess(sample, record_motion=1)


def test_incomplete_studies_and_changed_plan_fail(tmp_path):
    with pytest.raises(ValueError, match="roster"):
        simulation_summary([])
    with pytest.raises(ValueError, match="inventory"):
        observed_summary([], "later")
    (tmp_path / "plan.md").write_text("unregistered")
    with pytest.raises(ValueError, match="registration"):
        run(tmp_path, simulation=True)
