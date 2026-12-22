"""Frozen anatomical ranking, side consistency, volume and paired decision checks."""
import numpy as np
import pytest
from nibabel.affines import apply_affine

from pie.imaging.nigral_placement import posterior_core
from pie.imaging.nigral_rank import (
    contrast_features, fit_contrast_rank, ranked_posterior, soft_prediction, training_sample,
)
from pie.imaging.nigral_rank_metrics import rank_comparison, side_containment
from pie.imaging.nigral_sampling import ORIGIN, PATCH


def example():
    labels = np.zeros(PATCH, dtype=np.uint8)
    labels[9:24, 12:31, 4:12] = 11
    labels[56:71, 12:31, 4:12] = 12
    affine = np.diag([-2/3, 2/3, 2., 1.])
    target = affine.copy()
    target[:3, 3] = apply_affine(affine, ORIGIN)
    soft = np.broadcast_to(np.linspace(.01, .99, PATCH[2]), PATCH)
    return (labels, affine, PATCH, target, np.eye(4)), soft


def test_rank_moves_membership_but_never_posterior_boundaries_or_size():
    args, soft = example()
    old, _ = posterior_core(*args)
    new, _ = ranked_posterior(*args, soft=soft, qsm_rank=1-soft)
    for name, mask in old.items():
        np.testing.assert_array_equal(new[name], mask)
    for side in (101, 102):
        for key in ("soft", "assisted"):
            selected = new[key] == side
            assert selected.sum() == 108
            assert np.all(old["full"][selected] == side)
        up = np.argwhere(new["soft"] == side)[:, 2]
        down = np.argwhere(new["assisted"] == side)[:, 2]
        assert up.mean() > down.mean()+2
    only, _ = ranked_posterior(*args, soft=soft)
    assert "assisted" not in only
    np.testing.assert_array_equal(only["soft"], new["soft"])


def test_too_few_candidates_stays_empty_and_brain_coverage_still_applies():
    args, soft = example()
    new, _ = ranked_posterior(*args, soft=soft, qsm_rank=1-soft, volume_mm3=5000.)
    assert not any(new[k].any() for k in ("core", "soft", "assisted"))
    with pytest.raises(ValueError, match="brain"):
        ranked_posterior(*args, soft=soft, brain=np.zeros(PATCH, bool))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1., 1.01])
def test_rank_rejects_nonprobability_fields(bad):
    args, soft = example()
    qsm = soft.copy()
    qsm[0, 0, 0] = bad
    with pytest.raises(ValueError, match="bounded"):
        ranked_posterior(*args, soft=soft, qsm_rank=qsm)


def test_reverse_flip_is_in_model_lateral_dimension():
    import torch

    class Biased(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.linspace(-1, 1, PATCH[0]))

        def forward(self, image):
            return image+self.bias

    model = Biased()
    args, soft = example()
    label, scores = soft_prediction(model, soft)
    np.testing.assert_allclose(scores, scores[::-1], atol=1.e-6)
    assert not np.array_equal(label > 0, label[::-1] > 0)
    with pytest.raises(ValueError):
        soft_prediction(model, args[0]*0)


def test_development_sampling_folds_laterality_and_is_reproducible():
    args, x = example()
    features = contrast_features(x, 1-x)
    assert features.shape == (*PATCH, 17)
    np.testing.assert_array_equal(features, features[::-1])
    truth = args[0] > 0
    first = training_sample(x, 1-x, truth, np.random.default_rng(1))
    again = training_sample(x, 1-x, truth, np.random.default_rng(1))
    assert first[0].shape == (1280, 17)
    assert first[1][:256].all() and not first[1][256:768].any()
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        training_sample(x, 1-x, truth.astype(int), np.random.default_rng(1))
    with pytest.raises(ValueError):
        fit_contrast_rank(first[0], np.zeros_like(first[1]))


def test_side_containment_integrates_frequencies_and_retains_outside_denominator():
    select = np.zeros((6, 5, 5), np.uint8)
    select[0:2, 2, 2] = 101
    select[5, 2, 2] = 102
    truth = np.where(select == 101, .75, 0.)
    i = np.eye(4)
    assert side_containment(select, i, truth, i, i, side=101) == .75
    assert side_containment(select, i, truth, i, i, side=102) == 0.
    assert side_containment(select, i, select, i, i, side=101, code=102) == 0.
    shift = np.eye(4)
    shift[0, 3] = -1.
    assert side_containment(select, i, truth, i, shift, side=101) == .375
    assert side_containment(select*0, i, truth, i, i, side=101) is None
    with pytest.raises(ValueError):
        side_containment(select, i, truth*2, i, i, side=101)


def test_missing_case_cannot_improve_paired_conclusion():
    rows = [dict(core=[[.7]*2]*2, soft=[[.8]*2]*2, assisted=[[.9]*2]*2) for _ in range(6)]
    report = rank_comparison(rows, planned=6)
    assert report["soft"]["improved"] and report["soft"]["gained"] == 6
    assert report["soft"]["change_pp"]["median"] == pytest.approx(10.)
    rows[2]["assisted"] = [[None, .9], [.9, .9]]
    result = rank_comparison(rows, planned=6)["assisted"]
    assert result["adequate"] == result["complete"] == 5 and not result["improved"]
    assert result["change_pp"]["planned"] == 6
    with pytest.raises(ValueError, match="cohort"):
        rank_comparison(rows[:-1], planned=6)


def test_stronger_containment_can_fail_by_moving_too_much():
    rows = [dict(core=[[.74]*2]*2, soft=[[.75]*2]*2, assisted=[[.81]*2, [.90]*2]) for _ in range(4)]
    report = rank_comparison(rows, planned=4)
    assert report["soft"]["adequate"] == 4
    assert not report["assisted"]["improved"]
    assert report["assisted"]["sensitivity_change_pp"]["median"] == pytest.approx(9.)


def test_shared_shift_recovers_displacement_on_both_sides_without_wrapping():
    from pie.imaging.nigral_recenter import recenter_bilateral

    (labels, grid, *_), _ = example()
    soft = (labels > 0).astype(float)
    soft[0, -1, 0] = 1.
    moved = np.zeros_like(labels)
    moved[:, 3:, :] = labels[:, :-3, :]
    actual, scores, report = recenter_bilateral(labels, soft, (moved > 0)*1., grid)
    np.testing.assert_array_equal(moved, actual)
    np.testing.assert_array_equal(scores, actual > 0)
    assert report["step"] == [0, 3, 0] and report["distance_mm"] == pytest.approx(2.)


def test_translation_requires_two_correct_sides_and_structural_evidence():
    from pie.imaging.nigral_recenter import recenter_bilateral

    (labels, grid, *_), soft = example()
    with pytest.raises(ValueError, match="bounded"):
        recenter_bilateral(labels, soft, soft*0+.5, grid)
    fixed, _, report = recenter_bilateral(labels, soft, soft*.001+.5, grid)
    assert report["distance_mm"] == 0
    np.testing.assert_array_equal(fixed, labels)
    with pytest.raises(ValueError, match="hemisphere"):
        recenter_bilateral(labels[::-1], soft, soft, grid)
    with pytest.raises(ValueError, match="Both sides"):
        recenter_bilateral(labels*(labels == 11), soft, soft, grid)
    with pytest.raises(ValueError, match="orientation"):
        recenter_bilateral(labels, soft, soft, np.eye(4))


def test_bound_uses_twelve_best_complete_voxels_and_fails_with_eleven():
    from pie.imaging.nigral_rank_metrics import containment_ceiling

    grid = np.diag([2., 2., 2., 1.])
    pool = np.full((15, 1, 1), 101)
    truth = pool.copy()
    truth[:4] = 0
    args = (pool, grid, truth, grid, np.eye(4))
    assert containment_ceiling(*args, side=101, code=101) == pytest.approx(11/12)
    assert side_containment(*args, side=101, code=101) == pytest.approx(11/15)
    pool[:4] = 0
    assert containment_ceiling(*args, side=101, code=101) is None


def test_posterior_sensitivity_uses_native_coordinates_and_excludes_middle_plane():
    from pie.imaging.nigral_rank_metrics import posterior_reference_proxy

    truth = np.broadcast_to(np.array([11, 12])[:, None, None], (2, 5, 1))
    grid = np.diag([-1., -2., 1., 1.])
    proxy = posterior_reference_proxy(truth, grid, (12, 11))
    assert np.all(proxy[:, :3] == 0)
    assert np.all(proxy[0, 3:] == 2) and np.all(proxy[1, 3:] == 1)
    with pytest.raises(ValueError, match="Missing"):
        posterior_reference_proxy(truth, grid, (12, 10))


def test_gradient_search_preserves_sessions_and_never_sums_runs(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from verify_gradient_catalog import summarize

    rows = {"d/sub-a/ses-1/a.bval": (2, 32, 0), "d/sub-a/ses-2/b.bval": (2, 0, 32),
            "d/sub-a/ses-1/c.bval": (2, 0, 16), "d/sub-a/ses-1/d.bval": (2, 0, 16),
            "d/sub-a/ses-1/f_acq-spherical.bval": (2, 0, 32)}
    assert summarize(rows)["session_floor"] == 0
    rows["d/sub-a/ses-1/g.bval"] = (0, 0, 32)
    assert summarize(rows)["session_floor"] == 1 and summarize(rows)["count_floor"] == 0
    rows["d/sub-a/ses-1/h.bval"] = (1, 32, 32)
    assert summarize(rows)["count_floor"] == 0
    rows["d/sub-a/ses-1/i.bval"] = (2, 32, 32)
    assert summarize(rows)["count_floor"] == 1


def test_posterior_effects_keep_missing_people_and_use_the_least_covered_side():
    from pie.imaging.nigral_rank_metrics import posterior_comparison

    rows = [dict(core=[[.5]*2]*2, soft=[[.9, .4], [.9, .9]], assisted=[[.6]*2]*2) for _ in range(6)]
    result = posterior_comparison(rows, planned=6)
    assert result["soft"]["direction"] == "lower" and result["soft"]["lower"] == 6
    assert result["assisted"]["direction"] == "higher"
    rows[0]["assisted"] = [[.6, None], [.6, .6]]
    result = posterior_comparison(rows, planned=6)["assisted"]
    assert result["direction"] == "uncertain"
    assert result["higher"] == result["change_pp"]["complete"] == 5
    assert result["change_pp"]["planned"] == 6
    with pytest.raises(ValueError, match="cohort"):
        posterior_comparison(rows[1:], planned=6)
