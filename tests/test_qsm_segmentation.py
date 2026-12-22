"""Cross-fitted two-contrast segmentation and full-reference evaluation."""
import numpy as np
import pytest
from nibabel.affines import apply_affine

from pie.imaging import qsm_segmentation as seg
from pie.imaging.individual_nigra import PATCH
from pie.imaging.nigral_sampling import ORIGIN
from pie.imaging.qsm_evidence import anatomical_summary, placement_summary, transfer_dice


def example():
    labels = np.zeros(PATCH, np.uint8)
    labels[10:25, 10:36, 3:13] = 11
    labels[55:70, 10:36, 3:13] = 12
    grid = np.diag([-2/3, 2/3, 2., 1.])
    dest = grid.copy()
    dest[:3, 3] = apply_affine(grid, ORIGIN)
    x = np.broadcast_to(np.linspace(.01, .99, PATCH[-1]), PATCH)
    return labels, grid, dest, x


def test_cross_fit_calls_first_stage_only_on_other_cases(monkeypatch):
    x = np.broadcast_to(np.arange(10)[:, None, None], (10, 3, 17))
    y = np.zeros((10, 3), bool)
    visited = []

    def held_out(model, case, _):
        assert case not in model and len(model) == 8
        assert all(k % 5 != case % 5 for k in model)
        visited.append(case)
        return case

    monkeypatch.setattr(seg, "fit_contrast_rank", lambda a, b: set(a[:, 0]))
    monkeypatch.setattr(seg, "susceptibility_rank", held_out)
    monkeypatch.setattr(seg, "context_sample", lambda a, b, c, d, e: c)
    pairs = list(seg.cross_fitted_samples(x, y, lambda index: (index, None, None)))
    assert sorted(visited) == list(range(10))
    assert all(i == value for i, value in pairs)
    with pytest.raises(ValueError, match="case per fold"):
        list(seg.case_folds(4))


def test_adjacent_slice_mean_does_not_wrap_and_uses_both_neighbors():
    _, _, _, x = example()
    impulse = np.zeros(PATCH)
    impulse[:, :, 0] = 1.
    features = seg.context_features(x, 1-x, impulse)
    assert features.shape == (*PATCH, 30)
    assert np.all(features[:, :, 1, -1] == .5)
    assert np.all(features[:, :, 2:, -1] == 0.)
    with pytest.raises(ValueError):
        seg.context_features(x, 1-x, np.full(PATCH, np.nan))


def test_stratum_weights_reconstruct_the_weighted_crop_and_preserve_seed():
    labels, _, _, x = example()
    truth = labels != 0
    a, y, w = seg.context_sample(x, 1-x, x, truth, np.random.default_rng(2))
    assert a.shape == (2048, 30)
    assert y.sum() == 512
    assert w[y].sum() == pytest.approx(truth.sum()*2)
    assert w[~y].sum() == pytest.approx((~truth).sum())
    repeat = seg.context_sample(x, 1-x, x, truth, np.random.default_rng(2))
    for before, after in zip((a, y, w), repeat, strict=True):
        np.testing.assert_array_equal(before, after)
    with pytest.raises(ValueError):
        seg.context_sample(x, 1-x, x, labels, np.random.default_rng(2))
    with pytest.raises(ValueError):
        seg.context_sample(x, 1-x, x, np.ones(PATCH, bool), np.random.default_rng(2))


@pytest.mark.parametrize("bad", [np.nan, -1., np.inf, 0.])
def test_boundary_rejects_invalid_sampling_weights(bad):
    with pytest.raises(ValueError, match="weighted"):
        seg.fit_boundary(np.ones((2, 30)), [True, False], [1., bad])


def test_segmenter_uses_second_stage_to_change_support_and_rejects_missing_sides():
    labels, grid, dest, x = example()

    class FixedScores:
        def __init__(self, volume, columns):
            self.volume = volume
            self.columns = columns

        def predict_proba(self, features):
            assert features.shape == (np.prod(PATCH), self.columns)
            v = self.volume.ravel()
            return np.column_stack([1-v, v])

    p = (labels > 0)*.5
    p[0, 0, 0] = .9
    result = seg.segment_qsm(x, 1-x, voxel_model=FixedScores(x, 17), boundary_model=FixedScores(p, 30))
    np.testing.assert_array_equal(result.labels, labels)
    selected, full, _ = seg.project_qsm(result, grid, PATCH, dest, np.eye(4))
    for key in (101, 102):
        assert (selected == key).sum() == 108
        assert np.all(full[selected == key] == key)
    p[:40] = 0
    missing = seg.segment_qsm(x, 1-x, voxel_model=FixedScores(x, 17), boundary_model=FixedScores(p, 30))
    with pytest.raises(ValueError, match="Missing predicted side"):
        seg.project_qsm(missing, grid, PATCH, dest, np.eye(4))


def test_physical_projection_preserves_laterality_and_counts_remote_manual_voxels():
    labels, grid, dest, _ = example()
    truth = np.where(labels == 12, 1, np.where(labels == 11, 2, 0))
    assert transfer_dice(labels, grid, np.eye(4), truth, dest) == [1., 1.]
    assert transfer_dice(labels, grid, np.eye(4), truth, dest, (2, 1)) == [0., 0.]
    truth[:5, :, :] = 1
    volume = (labels == 12).sum()
    left, right = transfer_dice(labels, grid, np.eye(4), truth, dest)
    assert left == pytest.approx(2*volume/(volume+np.sum(truth == 1))) and right == 1
    tx = np.eye(4)
    tx[1, 3] = 12.
    assert transfer_dice(labels, grid, tx, truth, tx@dest) == [left, right]
    with pytest.raises(ValueError, match="outside"):
        transfer_dice(labels, grid, tx, truth, dest)


def test_anatomical_improvement_requires_complete_pairs_and_distinguishes_spatial_failure():
    def row(score):
        return {k: dict(dice=score, containment=.74, mm=1., present=True, error_mm3=1.)
                for k in ("left", "right")}

    data = [dict(t1=row(.7), qsm=row(.8), three=row(.85)) for _ in range(6)]
    result = anatomical_summary(data, planned=6)["qsm"]
    assert result["improved"] and not result["spatial"] and result["passed"] == 0
    data[0]["qsm"]["left"].update(present=False, dice=0., mm=None, containment=0.)
    result = anatomical_summary(data, planned=6)["qsm"]
    assert not result["improved"] and result["dice"]["planned"] == 6
    with pytest.raises(ValueError, match="Incomplete"):
        anatomical_summary(data, planned=7)


def test_adequacy_can_pass_while_an_incomplete_pair_blocks_improvement():
    def pair(x):
        return [[x, x], [x, x]]

    def observation():
        return dict(prior=pair(.70), mask_only=pair(.76), qsm=pair(.78),
                    prior_ceiling=pair(.74), ceiling=pair(.8),
                    proxy=dict(prior=pair(.6), mask_only=pair(.6), qsm=pair(.55)))

    cases = [{"20": observation(), "25": observation()} for _ in range(100)]
    result = placement_summary(cases)["20"]
    assert result["qsm"]["improved"] and not result["favorable_proxy"]
    assert result["recovered"] == result["newly_possible"] == 100
    cases[0]["20"]["qsm"][0][0] = None
    result = placement_summary(cases)["20"]
    assert result["qsm"]["adequate"] == 99 and result["adequate"]
    assert not result["qsm"]["improved"]
    with pytest.raises(ValueError, match="100"):
        placement_summary(cases[:-1])


def test_reference_only_offsets_use_native_units_and_keep_original_inputs():
    from pie.imaging.qsm_evidence import reference_diagnostics

    labels, grid, dest, _ = example()
    truth = np.where(labels == 12, 1, np.where(labels == 11, 2, 0))
    tx = np.eye(4)
    tx[1, 3] = 2.
    original = labels.copy()
    rows = reference_diagnostics(labels, grid, tx, truth, dest)
    for row in rows:
        assert row["anterior_mm"] == pytest.approx(2.)
        assert row["distance_mm"] == pytest.approx(2.)
        assert row["volume_ratio"] == 1.
        assert row["dice"] < row["centered_dice"] == 1.
    np.testing.assert_array_equal(labels, original)
    with pytest.raises(ValueError, match="both masks"):
        reference_diagnostics(labels*0, grid, tx, truth, dest)


def test_registered_inputs_require_matching_physical_grids_and_spatial_units(monkeypatch):
    import nibabel as nib
    from pie.imaging.individual_nigra import SHAPE

    _, grid, _, _ = example()
    image = np.broadcast_to(np.linspace(0., 1., SHAPE[-1], dtype=np.float32), SHAPE)
    a = nib.Nifti1Image(image, grid)
    b = nib.Nifti1Image(image, grid.copy())
    monkeypatch.setattr(seg, "segment_qsm", lambda t1, qsm, **kw: (t1, qsm))
    kwargs = dict(voxel_model=None, boundary_model=None)
    x, y = seg.segment_registered_qsm(a, b, **kwargs)
    assert x.shape == PATCH
    np.testing.assert_array_equal(x, y)
    b.header.set_xyzt_units("meter")
    with pytest.raises(ValueError, match="millimeter"):
        seg.segment_registered_qsm(a, b, **kwargs)
    b.header.set_xyzt_units("mm")
    b.affine[1, 3] += 1.
    with pytest.raises(ValueError, match="co-registered"):
        seg.segment_registered_qsm(a, b, **kwargs)


def test_crossed_grids_step_in_rotated_axes_and_keep_physical_center():
    from pie.imaging.qsm_evidence import sampling_grids

    _, grid, _, _ = example()
    shape = (48, 40, 32)
    grids = dict(sampling_grids(grid, shape))
    assert len(grids) == 8
    center = apply_affine(grid, ORIGIN+(np.array(PATCH)-1)/2)
    for code, dest in grids.items():
        q = apply_affine(np.linalg.inv(dest), center)
        offset = np.array([int(code[1]), int(code[1]), int(code[2])])*.5
        np.testing.assert_allclose(q, (np.array(shape)-1)/2-offset)
        assert abs(np.linalg.det(dest[:3, :3])) == pytest.approx(8.)
        assert (dest[1, 0] > 0) == (code[0] == "1")
    with pytest.raises(ValueError, match="geometry"):
        list(sampling_grids(grid, shape, spacing=-2))


def test_factorial_geometry_contrasts_pair_people_before_resampling():
    from pie.imaging.qsm_evidence import geometry_summary, sampling_grids

    _, grid, _, _ = example()
    rows = [{k: [.95, .8-.1*int(k[2])] for k, _ in sampling_grids(grid, PATCH)} for _ in range(5)]
    report = geometry_summary(rows, planned=5)
    assert report["all_eight"] == 0
    assert report["cells"]["000"]["passed"] == 5
    assert report["contrasts"]["slice"]["containment_pp"]["median"] == pytest.approx(-10.)
    assert report["contrasts"]["slice"]["pass_rate_pp"]["median"] == -100.
    assert report["contrasts"]["rotation"]["group_rate_difference_pp"] == 0.
    rows[0]["000"][0] = None
    report = geometry_summary(rows, planned=5)
    assert report["contrasts"]["slice"]["containment_pp"]["complete"] == 4
    assert report["cells"]["000"]["passed"] == 4
    rows[0].pop("000")
    with pytest.raises(ValueError, match="Missing"):
        geometry_summary(rows, planned=5)


def test_subdivision_boundary_and_outside_points():
    from pie.imaging.nigral_rank_metrics import side_containment
    from pie.imaging.qsm_evidence import sampled_overlap

    g = np.eye(4)
    g[2, 3] = .5
    args = (np.full((1, 1, 1), 101), g, np.ones((1, 1, 1)), np.eye(4))
    baseline = side_containment(*args, np.eye(4), side=101, code=1)
    assert sampled_overlap(*args, side=101, code=1, subdivisions=5) == baseline == .4
    for n in (6, 12):
        assert sampled_overlap(*args, side=101, code=1, subdivisions=n) == .5
        assert sampled_overlap(*args, side=102, code=1, subdivisions=n) is None


def test_subdivision_checks_and_chunking():
    from pie.imaging.qsm_evidence import sampled_overlap

    args = (np.full((33, 1, 1), 102), np.eye(4), np.ones((32, 1, 1)), np.eye(4))
    assert sampled_overlap(*args, side=102, code=1, subdivisions=6) == 32/33
    for n in (0, 17, 2.5, True):
        with pytest.raises(ValueError):
            sampled_overlap(*args, side=102, code=1, subdivisions=n)
    args[2][31] = np.nan
    with pytest.raises(ValueError):
        sampled_overlap(*args, side=102, code=1, subdivisions=6)
