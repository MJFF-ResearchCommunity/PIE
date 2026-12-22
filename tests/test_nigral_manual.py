"""Test independent anatomical scoring in physical space."""
import nibabel as nib
import numpy as np
import pytest

from pie.imaging.nigral_manual import (
    downsample_anatomy, manual_header_views, manual_sides, paired_manual_sides, score_positions,
    summarize_containment, whole_centers,
)
from pie.imaging.nigral_sampling import MANUAL, ORIGIN
from pie.imaging.individual_nigra import PATCH


def atlas():
    raw = np.zeros((12, 14, 18), np.float32)
    raw[2:4, 2:4, 10:13] = 3
    raw[8:10, 2:4, 10:13] = 4
    raw[5, 5, 17] = 5
    return nib.Nifti1Image(raw, np.diag([2., 2., 2., 1.]))


def test_labels_require_correct_physical_order_and_matching_object():
    image = atlas()
    opts = dict(reference_shape=image.shape, reference_affine=image.affine)
    labels, ref = manual_sides(image, left=3, right=4, **opts)
    assert set(np.unique(labels)) == {0, 1, 2}
    assert ref["volumes"] == pytest.approx([96, 96])
    assert ref["centers"][0] == [5., 5., 22.]
    with pytest.raises(ValueError, match="hemisphere"):
        manual_sides(image, left=4, right=3, **opts)
    with pytest.raises(ValueError, match="grids"):
        manual_sides(image, left=3, right=4, reference_shape=image.shape, reference_affine=np.eye(4))
    image.dataobj[1, 2, 17] = .5
    with pytest.raises(ValueError, match="integer"):
        manual_sides(image, left=3, right=4, **opts)


def test_anatomy_decimation_retains_world_origin_and_doubles_spacing():
    image = atlas()
    image.affine[:3, 3] = [15., 6., -12.]
    result = downsample_anatomy(image)
    assert result.shape == (6, 7, 9)
    np.testing.assert_allclose(result.affine[:3, 3], image.affine[:3, 3])
    np.testing.assert_allclose(result.affine[:3, :3], 2*image.affine[:3, :3])
    assert image.dataobj[5, 5, 17] == 5.


def test_all_positions_must_meet_both_volume_and_containment():
    image = atlas()
    grid = image.affine
    ref, _ = manual_sides(image, left=3, right=4, reference_shape=image.shape, reference_affine=grid)
    pred = np.where(ref, ref+100, 0)
    one = [(pred, grid)]
    result = score_positions(one, ref, grid, np.eye(4))
    assert result["passed"] and result["worst"] == 1.
    shift = grid.copy()
    shift[0, 3] += 2.
    result = score_positions(one+[(pred, shift)], ref, grid, np.eye(4))
    assert not result["passed"] and result["worst"] == .5
    pred[2, 2, 10] = 0
    assert not score_positions(one, ref, grid, np.eye(4))["passed"]
    pred[pred == 101] = 0
    missing = score_positions(one, ref, grid, np.eye(4))
    assert not missing["passed"] and missing["worst"] is None
    assert missing["positions"][0]["containment"] == [None, 1.]
    pred[pred == 102] = 0
    pred[ref == 1] = 101
    left = score_positions([(pred, shift)], ref, grid, np.eye(4))
    assert left["positions"][0]["containment"] == [.5, None]
    assert not left["passed"] and left["worst"] is None


def test_whole_centers_include_crop_offset_and_las_handedness():
    labels = np.zeros(PATCH, np.uint8)
    labels[-1, 0, 0], labels[0, 0, 0] = MANUAL
    affine = np.diag([-1., 1., 1., 1.])
    transform = np.eye(4)
    transform[:3, 3] = [1., 2., 3.]
    centers = whole_centers(labels, affine, transform)
    expected = nib.affines.apply_affine(transform @ affine, ORIGIN)
    np.testing.assert_allclose(centers[1], expected)
    assert centers[1, 0]-centers[0, 0] == PATCH[0]-1


def test_paired_manual_masks_match_original_codes_and_require_disjoint_sides():
    x = atlas()
    opts = dict(reference_shape=x.shape, reference_affine=x.affine)
    a = nib.Nifti1Image((x.dataobj == 3).astype("u1"), x.affine)
    b = nib.Nifti1Image((x.dataobj == 4).astype("u1")*255, x.affine)
    packed, summary = paired_manual_sides(a, b, **opts)
    truth, expected = manual_sides(x, left=3, right=4, **opts)
    np.testing.assert_array_equal(packed, truth)
    assert summary == expected
    with pytest.raises(ValueError, match="hemisphere"):
        paired_manual_sides(b, a, **opts)
    with pytest.raises(ValueError, match="overlap"):
        paired_manual_sides(a, a, **opts)
    b.dataobj[0, 0, 0] = 1
    with pytest.raises(ValueError, match="binary"):
        paired_manual_sides(a, b, **opts)
    b.affine[0, 3] += .01
    with pytest.raises(ValueError, match="grids"):
        paired_manual_sides(a, b, **opts)


def test_anatomy_summary_retains_unregistered_and_missing_sides():
    failed = {"issue": "registration"}
    x = atlas()
    ref, _ = manual_sides(x, left=3, right=4, reference_shape=x.shape, reference_affine=x.affine)
    pred = np.where(ref, ref+100, 0)

    def case(sample):
        p = score_positions([(sample, x.affine)]*2, ref, x.affine, np.eye(4))
        grid = {s: dict.fromkeys(("full", "fixed", "core"), p) for s in ("2.0", "2.5")}
        return dict(issue="", center_mm=[0., 2.], grid=grid)

    good = case(pred)
    assert summarize_containment([good], planned=1)["grid"]["2.0"]["fixed"]["passed"]
    with pytest.raises(ValueError, match="denominator"):
        summarize_containment([good], planned=2)
    pred[pred == 102] = 0
    result = summarize_containment([failed, good, case(pred)], planned=3)
    assert result["issues"] == {"registration": 1}
    rule = result["grid"]["2.0"]["full"]
    assert not rule["passed"]
    assert (rule["passing"], rule["evaluated"], rule["complete_sides"], rule["volume_failures"]) == (1, 2, 1, 1)
    assert summarize_containment([failed], planned=1)["center_median_mm"] is None


def reference_headers():
    x = atlas()
    shifted = x.affine.copy()
    shifted[1, 3] += .35
    left = nib.Nifti1Image((x.dataobj == 3).astype("u1"), shifted)
    right = nib.Nifti1Image((x.dataobj == 4).astype("u1"), shifted)
    for im in (x, left, right):
        im.set_sform(im.affine, code=1)
        im.set_qform(im.affine, code=1)
        im.header.set_xyzt_units("mm")
    return x, left, right


def test_header_views_preserve_foreground_and_do_not_override_strict_checks():
    x, a, b = reference_headers()
    with pytest.raises(ValueError, match="grids"):
        paired_manual_sides(a, b, reference_shape=x.shape, reference_affine=x.affine)
    truth, views = manual_header_views(x, x, a, b)
    assert np.count_nonzero(truth) == 24
    assert views["index"]["max_corner_mm"] == 0.
    assert views["sform"]["max_corner_mm"] == pytest.approx(.35)
    assert views["qform"]["stats"]["centers"][1][1] == pytest.approx(5.35)
    assert views["index"]["stats"]["centers"][1][1] == 5.
    assert a.affine[1, 3] == pytest.approx(.35)


def test_scanner_codes_left_right_agreement_and_distant_corners_are_required():
    x, a, b = reference_headers()
    b.set_qform(b.affine, code=2)
    with pytest.raises(ValueError, match="scanner"):
        manual_header_views(x, x, a, b)
    b.set_qform(x.affine, code=1)
    with pytest.raises(ValueError, match="Within-pair"):
        manual_header_views(x, x, a, b)
    drift = x.affine.copy()
    drift[0, 0] += .11
    for im in (a, b):
        im.set_qform(drift, code=1)
    with pytest.raises(ValueError, match="displacement"):
        manual_header_views(x, x, a, b)
