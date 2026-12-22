"""Physical sampling, hemisphere checks and independent coverage evaluation."""
import numpy as np
import pytest
from nibabel.affines import apply_affine

from pie.imaging.nigral_reference import (
    fixed_volume, paired_geometry, posterior_selections, reference_containment, sample_count,
)
from pie.imaging.nigral_sampling import ORIGIN, PATCH

I = np.eye(4)


def paired():
    roi = np.zeros((6, 2, 2), int)
    roi[0, 0, 0], roi[5, 0, 0] = 101, 102
    return roi, roi % 10


def test_reference_millimeters_out_of_bounds_count_as_misses():
    roi, ref = paired()
    out = reference_containment(roi, I, ref, I, I)
    assert all(r == dict(voxels=1, samples=125, outside=0, containment=1.) for r in out)
    offset = I.copy()
    offset[0, 3] = .4
    left, right = reference_containment(roi, I, ref, I, offset)
    assert left["containment"] == right["containment"] == .6
    assert left["outside"] == 0 and right["outside"] == 50
    assert reference_containment(roi, I, ref, offset, offset) == out


def test_reference_rejects_wrong_side_absent_side_and_reflection():
    roi, ref = paired()
    for a, b in ((roi[::-1], ref), (roi, ref[::-1]), (roi, ref * (ref == 1)),
                 (roi * (roi == 102), ref), (roi, ref + 1)):
        with pytest.raises(ValueError):
            reference_containment(a, I, b, I, I)
    with pytest.raises(ValueError, match="proper rigid"):
        reference_containment(roi, I, ref, I, np.diag([-1., 1., 1., 1.]))


def test_manual_reference_perturbation_only_changes_scoring():
    patch = np.zeros(PATCH, dtype=np.uint8)
    patch[10:22, 10:22, 4:10] = 11
    patch[53:65, 12:24, 4:10] = 12
    source = np.diag([-2/3, 2/3, 2., 1.])
    local = source.copy()
    local[:3, 3] = apply_affine(source, ORIGIN)
    args = (patch, source, PATCH, local, I)
    regions = posterior_selections(*args, volume_mm3=96.)
    roi = regions["fixed"]
    assert np.count_nonzero(roi) == 216
    truth = (patch == 12).astype(int) + 2*(patch == 11)
    assert all(r["containment"] == 1. for r in reference_containment(roi, local, truth, local, I))
    truth[roi == 101] = 0
    assert reference_containment(roi, local, truth, local, I)[0]["containment"] == 0.
    check = posterior_selections(*args, volume_mm3=96.)
    for k in regions:
        np.testing.assert_array_equal(regions[k], check[k])


def test_physical_volume_rounds_up_and_enforces_valid_grid():
    for size, want in ((2., 12), (1.5, 29)):
        assert sample_count(np.diag([-size, size, size, 1.]), 96.) == want
    for amount in (0, np.inf, np.nan, -1):
        with pytest.raises(ValueError):
            sample_count(I, amount)
    with pytest.raises(ValueError):
        sample_count(np.zeros((4, 4)), 96.)


def test_volume_uses_occupancies_then_centroid_then_index_and_never_pads():
    labels = np.array([101]*4 + [102]*3).reshape(-1, 1, 1)
    counts = np.array([[50, 64], [55, 57], [55, 57], [55, 62]] + [[64, 64]]*3, np.uint8)
    chosen = fixed_volume(labels, counts, I, volume_mm3=2)
    assert np.flatnonzero(chosen).tolist() == [1, 3, 4, 5]
    too_large = fixed_volume(labels, counts, I, volume_mm3=4)
    assert np.flatnonzero(too_large).tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="per selected"):
        fixed_volume(labels, counts[:-1], I, volume_mm3=2)
    with pytest.raises(ValueError, match="paired"):
        fixed_volume(labels, counts[:, ::-1], I, volume_mm3=2)


def test_each_side_and_position_must_pass_and_missing_results_are_retained():
    def region(c, n=12):
        return [dict(containment=c, voxels=n), dict(containment=1., voxels=12)]

    good = dict(full=region(.8), fixed=region(.85))
    rows = [[good, dict(full=region(.74), fixed=region(.75))],
            [good, dict(full=region(.8), fixed=region(.9, 11))],
            [good, dict(full=region(.7), fixed=None)]]
    report = paired_geometry(rows, comparator="fixed")
    assert report["gained"] == report["lost"] == 1
    assert report["fixed"]["sufficient_size"] == report["fixed"]["adequate"] == 1
    assert report["change_pp"]["planned"] == 3 and report["change_pp"]["complete"] == 2
    assert report["fixed"]["worst_percent"]["median"] == 80.
    with pytest.raises(ValueError, match="two grid"):
        paired_geometry([[good]], comparator="fixed")
