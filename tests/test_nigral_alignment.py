"""Synthetic controls for reverse encoding, physical orientation and SN placement."""
import nibabel as nib
import numpy as np
import pytest

from pie.imaging.nigral_alignment import centers, centroid_distances, manual_overlap, rigid_alignment
from pie.imaging.paired_dwi import correct_reversed, validate_pair


def _pair():
    forward = nib.Nifti1Image(np.ones((8, 8, 8, 4)), np.eye(4))
    reverse = nib.Nifti1Image(np.ones((8, 8, 8, 2)), np.eye(4))
    b = np.array([0, 0, 1000, 2000])
    v = np.array([[0., 1., 1., 0.], [0., 0., 0., 1.], [0., 0., 0., 0.]])
    return dict(forward=forward, reverse=reverse, gradients=(b, v),
                reverse_gradients=(np.zeros(2), np.zeros((3, 2))),
                metadata=dict(PhaseEncodingDirection="j-", TotalReadoutTime=.05),
                reverse_metadata=dict(PhaseEncodingDirection="j", TotalReadoutTime=.034))


def test_reverse_pair_preserves_readout_differences_and_only_resets_true_zeros():
    pair = _pair()
    b, v, rows, changed = validate_pair(**pair)
    assert changed == 1
    np.testing.assert_allclose(rows, [[0, -1, 0, .05], [0, 1, 0, .034]])
    np.testing.assert_array_equal(b, pair["gradients"][0])
    np.testing.assert_array_equal(v[:, 2:], pair["gradients"][1][:, 2:])
    assert not v[:, :2].any() and pair["gradients"][1][0, 1] == 1


@pytest.mark.parametrize("direction", ["j-", "i", None])
def test_reverse_metadata_is_required_and_checked(direction):
    pair = _pair()
    pair["reverse_metadata"]["PhaseEncodingDirection"] = direction
    with pytest.raises(ValueError):
        validate_pair(**pair)


def test_bad_geometry_and_wrong_reverse_series_rejected():
    pair = _pair()
    pair["reverse"].affine[0, 3] = 1.
    with pytest.raises(ValueError, match="grid"):
        validate_pair(**pair)
    pair = _pair()
    pair["reverse_gradients"][0][1] = 1000
    pair["reverse_gradients"][1][0, 1] = 1
    with pytest.raises(ValueError, match="baselines"):
        validate_pair(**pair)
    pair = _pair()
    pair["gradients"][0][1] = 5
    with pytest.raises(ValueError, match="nominal"):
        validate_pair(**pair)


def test_correction_does_not_silently_accept_preprocessed_or_constant_input(tmp_path):
    with pytest.raises(ValueError, match="Raw"):
        correct_reversed(**_pair(), raw=False, work_dir=tmp_path, fsl_dir=tmp_path)
    with pytest.raises(ValueError, match="Constant"):
        correct_reversed(**_pair(), raw=True, work_dir=tmp_path, fsl_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_centroid_distance_in_mm_and_order_with_reflected_storage():
    labels = np.zeros((9, 4, 3), np.int16)
    labels[1, 1, 1] = 172
    labels[7, 1, 1] = 191
    labels[0, 1, 1] = 92
    affine = np.diag([-2., 3., 4., 1.])
    actual = centers(labels, affine)
    np.testing.assert_allclose(actual, [[-14., 3., 4.], [-2., 3., 4.]])
    with pytest.raises(ValueError, match="order"):
        centers(labels, np.eye(4))
    tx = np.eye(4)
    tx[:3, 3] = [1., 3., -2.]
    target = actual + [1., 3., -2.]
    np.testing.assert_allclose(centroid_distances(actual, target, tx), [0., 0.])
    tx[0, 0] = -1
    with pytest.raises(ValueError, match="rigid"):
        centroid_distances(actual, target, tx)


def test_manual_posterior_containment_can_fail_with_good_whole_sn_overlap():
    lab = np.zeros((20, 12, 3), np.int16)
    lab[2:5, 2:10, 1], lab[14:17, 2:10, 1] = 71, 92
    lab[2:5, 2:6, 1], lab[14:17, 2:6, 1] = 171, 192
    ref = np.where(lab > 0, lab % 10 + 2, 0).astype(np.int16)
    prediction = nib.Nifti1Image(lab, np.eye(4))
    manual = nib.Nifti1Image(ref, np.eye(4))
    assert manual_overlap(prediction, manual, (3, 4))["passed"]
    ref[2:5, 2:4, 1] = 0
    stats = manual_overlap(prediction, manual, (3, 4))
    assert not stats["passed"] and stats["right"]["passed"]
    assert stats["left"]["dice"] > .8 and stats["left"]["containment"] == .5
    manual.affine[1, 3] = 3
    with pytest.raises(ValueError):
        manual_overlap(prediction, manual, (3, 4))


def test_rigid_transform_maps_fixed_ras_points_to_moving_ras():
    pytest.importorskip("SimpleITK")
    points = np.indices((40, 39, 38))
    signal = sum(w * np.exp(-sum(((d-v)/s)**2 for d, v in zip(points, center)))
                 for center, w, s in [((12, 12, 13), 5, 4), ((26, 15, 23), 2, 7), ((20, 27, 18), 4, 5)])
    fixed = nib.Nifti1Image(signal, np.eye(4))
    aff = np.eye(4)
    aff[:3, 3] = [4., -3., 1.]
    moving = nib.Nifti1Image(signal, aff)
    _, tx = rigid_alignment(fixed, moving)
    result = nib.affines.apply_affine(tx, [[12, 12, 13], [26, 15, 23]])
    np.testing.assert_allclose(result, [[16., 9., 14.], [30., 12., 24.]], atol=.35)
