"""Geometry and denominator controls for regional diffusion repeat experiments."""
import numpy as np
import pytest
import nibabel as nib
from scipy.spatial.transform import Rotation

from pie.imaging.water_geometry import (
    heldout_topup, image_correlation, locate_samples, mutual_voxels, rigid_ras_map,
)
from pie.imaging.water_pairs import match_samples, stratum_report
from pie.imaging.water_support import spatial_selections


def test_coordinate_lookup_requires_unique_complete_original_signal():
    image = np.arange(108).reshape(3, 3, 3, 4)
    image[1, 1, 1, :3] = image[1, 2, 0, :3]
    rows = image[[1, 1], [2, 1], [0, 1]]
    np.testing.assert_array_equal(locate_samples(image, rows), [[1, 2, 0], [1, 1, 1]])
    with pytest.raises(ValueError, match="Duplicate"):
        locate_samples(image, rows[[0, 0]])
    with pytest.raises(ValueError, match="exactly"):
        locate_samples(image, rows+999)
    image[1, 1, 1] = rows[0]
    with pytest.raises(ValueError, match="exactly"):
        locate_samples(image, rows[:1])


def test_reciprocal_physical_matches_ignore_other_hemisphere_and_array_orientation():
    a = np.array([[0, 0, 0], [2, 0, 1], [3, 0, 1]])
    b = a.copy()
    b[:, 0] = 4 - b[:, 0]
    aff = np.diag([-2., 2., 2., 1.])
    aff[0, 3] = 13.
    left = (a, np.diag([2., 2., 2., 1.]), [1, 2, 2])
    right = (b, aff, [1, 2, 1])
    tx = np.eye(4)
    tx[0, 3] = 5
    index, dist = mutual_voxels(left, right, tx)
    assert index.tolist() == [[0, 0], [1, 1]]
    np.testing.assert_allclose(dist, 0.)
    tx[0, 0] = -1.
    with pytest.raises(ValueError, match="rigid"):
        mutual_voxels(left, right, tx)


def test_exact_ties_and_nonreciprocal_neighbors_cannot_duplicate_a_voxel():
    a = (np.array([[0, 0, 0], [1, 0, 0]]), np.eye(4), [1, 1])
    b = (np.array([[0, 0, 0]]), np.eye(4), [1])
    b[1][0, 3] = .5
    assert len(mutual_voxels(a, b, np.eye(4))[0]) == 0
    b[1][0, 3] = .49
    assert mutual_voxels(a, b, np.eye(4))[0].tolist() == [[0, 0]]
    b[1][1, 3] = 1.
    assert len(mutual_voxels(a, b, np.eye(4))[0]) == 0


def test_ants_translation_uses_centered_physical_map():
    m = Rotation.from_rotvec([.03, .7, -.3]).as_matrix()
    origin = np.array([18., -32., 10.])
    delta = np.array([2., -4., -6.])

    class Transform:
        parameters = np.r_[m.ravel(), delta]

        def apply_to_point(self, p):
            return m @ (p-origin) + origin + delta

    tx = rigid_ras_map(Transform())
    sign = np.array([-1., -1., 1.])
    np.testing.assert_allclose(nib.affines.apply_affine(tx, origin*sign), (origin+delta)*sign)


def test_opposing_frames_must_be_separate_and_physically_compatible(tmp_path):
    y = np.arange(54, dtype=np.float32).reshape(3, 3, 3, 2)
    image = nib.Nifti1Image(y, np.eye(4))
    mask = np.ones(y.shape[:3], bool)
    assert image_correlation(y[..., 0], y[..., 1], mask) == pytest.approx(1.)
    with pytest.raises(ValueError):
        image_correlation(y[..., 0], np.ones_like(mask), mask)
    for reverse in (nib.Nifti1Image(y[..., :1], np.eye(4)),
                    nib.Nifti1Image(y, np.diag([1., 2., 1., 1.]))):
        with pytest.raises(ValueError, match="matched"):
            heldout_topup(image, reverse, {}, {}, mask, fsl_dir=tmp_path, scratch=tmp_path)


def test_subsets_share_untouched_voxel_order():
    indices = np.arange(24)[:, None]*np.array([[1, 0, 0]])
    side = np.repeat([1, 2], 12)
    occ = np.tile([[60, 64], [40, 50]], (12, 1))
    args = (side, np.diag([2., 2., 2., 1.]), (24, 1, 1), occ)
    masks = spatial_selections(indices, *args)
    assert masks["interior"].sum() == 12
    assert masks["fixed"].all() and masks["full"].all()
    with pytest.raises(ValueError, match="order"):
        spatial_selections(indices[::-1], *args)


def example():
    return dict(affine=np.eye(4), atlas_side=np.repeat([1, 2], 4),
                atlas_coords=np.arange(8)[:, None]*np.array([[1, 0, 0]]),
                atlas_control=np.full(8, .2), atlas_negative=np.zeros(8, bool),
                atlas_sd=np.full(8, .05), atlas_f=np.full(8, .2))


def test_only_jointly_valid_fits_enter_recovered_and_stable_groups():
    a, b = example(), example()
    a["atlas_control"][0] = np.nan
    a["atlas_negative"][0] = True
    b["atlas_control"][1] = np.nan
    b["atlas_f"][:2] += .1
    a["atlas_sd"][1] = np.inf
    a["atlas_f"][2] = np.nan
    r = match_samples(a, b, "atlas", np.eye(4))
    assert r["matched"] == 8 and r["valid"] == 7
    assert r["shared"] == [None, None]  # 3 of 4 on one side falls short.
    assert r["strata"]["stable"]["counts"] == [1, 4]
    assert r["strata"]["negative"]["counts"] == [1, 0]
    assert r["strata"]["high"]["counts"] == [1, 0]
    assert r["strata"]["recovered"]["median"] == pytest.approx(10.)
    report = stratum_report([r, None], [[.1, .12], [.2, .15]])
    assert report["any"]["recovered_minus_stable"]["complete"] == 1
    assert report["three_per_side"]["recovered_minus_stable"]["complete"] == 0
    assert report["matched_region"]["planned"] == 2
    assert not report["matched_region"]["passed"]
