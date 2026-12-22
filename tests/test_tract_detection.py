"""Spatial sampling, constrained estimation and calibrated weak-source decisions."""
import numpy as np
import pytest

from pie.imaging.anatomical_separation import separation_weights
from pie.imaging.mixed_frames import BASIS
from pie.imaging.nigral_origin import Geometry
from pie.imaging.regional_signal import UnresolvedRegion
from pie.imaging.tract_challenge import FRACTIONS
from pie.imaging.tract_evidence import _calls, intervention_summary
from pie.imaging.tract_profiles import build_templates, integrated_tract, tract_weights
from pie.imaging.weak_sources import choose_schedule, design_report, null_limits, ring, weak_scores


def _atlas():
    mask = np.zeros((19, 11, 11), dtype=int)
    mask[4, 5, [5, 7]] = [16, 10]
    mask[14, 5, [5, 7]] = [15, 9]
    prob = np.zeros((2, *mask.shape))
    prob[[0, 1], [4, 14], 5, 5] = [75., 25.]
    grid = np.eye(4)
    grid[:3, 3] = [-9., -5., -5.]
    return mask, prob, grid, np.eye(4), np.array([[-5., 0., 0.], [5., 0., 0.]])


def test_tract_origins_follow_anatomy_and_preserve_sides():
    fields, stress = build_templates(*_atlas())
    center = np.array([4., 7., -8.])
    points = center+np.array([[0., 0., 0.], [0., 0., .5]])
    for side, expected in enumerate((.75, .25)):
        np.testing.assert_allclose(stress.sample(points, center, side)[:, 0], [expected, expected/2])
        peduncle, lemniscus = fields.sample(center, center, side)
        assert peduncle > lemniscus > 0
    with pytest.raises(UnresolvedRegion, match="tract_field"):
        fields.sample(center+100, center, 0)


def test_reject_flipped_or_shifted_atlas():
    m, c, g, t, o = _atlas()
    with pytest.raises(ValueError, match="reversed"):
        build_templates(m[::-1], c, g, t, o)
    with pytest.raises(ValueError, match="reversed"):
        build_templates(m, c[::-1], g, t, o)
    t[1, 3] = 11.
    with pytest.raises(UnresolvedRegion, match="template_registration"):
        build_templates(m, c, g, t, o)


def test_subvoxel_translation_and_field_loss():
    mask = np.zeros((5, 4, 3), dtype=bool)
    mask[2, 1, 1] = True
    a = np.eye(4)
    np.testing.assert_array_equal(integrated_tract(mask, a, mask.shape, a), mask)
    b = a.copy()
    b[0, 3] = .5
    fractions = integrated_tract(mask, a, mask.shape, b)
    assert fractions.sum() == 1.
    np.testing.assert_array_equal(fractions[1:3, 1, 1], [.5, .5])
    b[0, 3] = 10.
    with pytest.raises(UnresolvedRegion):
        integrated_tract(mask, a, mask.shape, b)
    with pytest.raises(ValueError):
        integrated_tract(mask.astype(float), a, mask.shape, a)


def test_linear_tract_separation_recovers_known_mixture():
    occupancy = np.linspace(.1, .9, 16)
    w = tract_weights(occupancy, occupancy > .5)
    signal = .6*occupancy+.2*(1.-occupancy)
    assert w["separate"] @ signal == pytest.approx(.6)
    assert w["hard"] @ signal < .6 and w["soft"] @ signal < .6
    assert w["separate"] @ (1.-occupancy) == pytest.approx(0.)


@pytest.mark.parametrize("x", [[.5, .5], [.49, .51]])
def test_indistinguishable_tract_is_unresolved(x):
    with pytest.raises(UnresolvedRegion):
        tract_weights(x, [True, False])


def test_tract_covariance_retains_target_and_neighbor_constraints():
    rng = np.random.default_rng(49)
    xyz = np.indices((6, 6, 5)).reshape(3, -1).T
    f = rng.dirichlet([1., 1., 2.], len(xyz))
    geom = Geometry(f, xyz*2., xyz[:, 2])
    a, p = [f[:, 2:]*rng.dirichlet([1., 1., 2.], len(xyz))[:, :2] for _ in range(2)]
    before = separation_weights(geom, a)
    after = separation_weights(geom, a, tracts=p)
    assert np.linalg.norm(after @ p) < np.linalg.norm(before @ p)
    np.testing.assert_allclose(after @ np.column_stack((f, a)), [1, 0, 0, 0, 0], atol=1.e-12)
    np.testing.assert_allclose(separation_weights(geom, a, tracts=p*0), before)
    with pytest.raises(ValueError):
        separation_weights(geom, a, tracts=np.ones_like(p))
    with pytest.raises(ValueError):
        separation_weights(geom, a, method="atlas", tracts=p)


def test_schedule_rejects_missing_rank_and_resolves_ties():
    report = choose_schedule()
    assert len(report["candidates"]) == 16
    assert all(not r["identified"] for r in report["controls"])
    assert not design_report(ring(3, 25))["eligible"]
    selected = report["selected"]
    assert selected["count"] == 5 and selected["tilt"] == 25
    assert selected["count"]*selected["directions"] == 300
    assert selected["factor"] == pytest.approx(design_report(ring(6, 25))["factor"])
    assert selected["factor"] < report["original"]["factor"]


@pytest.mark.parametrize("n,t", [(2, 25), (6, 26), (4, 0)])
def test_invalid_ring(n, t):
    with pytest.raises(ValueError):
        ring(n, t)


def test_split_sign_reversal_cannot_count_as_agreement():
    p = ring(5, 25)
    observed = p @ (.02*BASIS[1]) @ p.transpose(0, 2, 1)+.1*BASIS[3]
    coef = np.tile(observed, (3, 1, 2, 1, 1, 1))
    _, norms, scores = weak_scores(coef, p)
    np.testing.assert_allclose(norms, [[.02, .1]])
    np.testing.assert_allclose(scores, norms)
    coef[-1] *= -1
    _, same, scores = weak_scores(coef, p)
    np.testing.assert_allclose(same, norms)
    np.testing.assert_array_equal(scores, np.zeros_like(norms))
    with pytest.raises(ValueError):
        weak_scores(coef[:, :, :1], p)


def test_absence_calibration_uses_max_per_case_and_excludes_present_component():
    silent = np.zeros((40, 2))
    pure_a = np.column_stack([np.full(40, 100.), np.arange(40)])
    pure_s = pure_a[::-1, ::-1]
    silent[0, 1] = 41.
    np.testing.assert_array_equal(null_limits(silent, pure_a, pure_s), [38., 39.])
    with pytest.raises(ValueError):
        null_limits(silent[:-1], pure_a[:-1], pure_s[:-1])


def test_strict_exceedance_and_missing_cases():
    scenes = {k: dict(agreement=[.1, .1]) for k in FRACTIONS}
    scenes["a10"] = dict(agreement=[.1, .2])
    result = _calls([dict(tract=dict(scenes=scenes))], {"agreement": [.1, .1]}, "agreement")
    assert result["counts"]["a10"] == {"scanner": 1}
    assert result["counts"]["silent"] == {"neither": 1}
    assert result["missing"] == 59 and not result["passed"]
    with pytest.raises(ValueError):
        intervention_summary([], {})
