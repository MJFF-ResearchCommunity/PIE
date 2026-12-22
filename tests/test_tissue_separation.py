"""Controlled tests of tissue weights, identifiable frame separation and abstention."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pie.imaging.amplitude_range import AmplitudeRange, CLASSES
from pie.imaging.anatomical_separation import NeighborAtlas, separation_weights
from pie.imaging.mixed_frames import (
    BASIS, amplitudes, calibrate_sources, frame_design, separate_frames, source_set, threshold_sources,
)
from pie.imaging.nigral_origin import Geometry
from pie.imaging.regional_signal import UnresolvedRegion
from pie.imaging.separation_pairs import spatial_summary
from pie.imaging.separation_phantom import NOMINAL, POSES


def _geometry():
    rng = np.random.default_rng(24)
    p = np.indices((7, 7, 5)).reshape(3, -1).T
    f = rng.dirichlet([1., 1., 2.], len(p))
    profiles = f[:, 2:]*rng.dirichlet([1., 1., 2.], len(p))[:, :2]
    return Geometry(f, p*2., p[:, 2]), profiles


def test_training_center_and_laterality():
    labels = np.zeros((60, 31, 31), dtype=np.uint8)
    # RAS grid with posterior origin at y=14.
    for x, sn, stn, rn, sign in [(15, 12, 10, 14, -1), (44, 11, 9, 13, 1)]:
        labels[x, [14, 16], 15] = sn
        labels[x+sign*2, 17, 16] = stn
        labels[x-sign*2, 15, 15] = rn
    atlas = NeighborAtlas.fit([(labels, np.eye(4))])
    for side, x in enumerate([-2., 2.]):
        f = np.array([[0., .3, .7], [.5, 0., .5]])
        g = Geometry(f, np.array([[x, 3., 1.], [-x, 1., 0.]]), np.zeros(2, int))
        np.testing.assert_allclose(atlas.sample(g, np.zeros(3), side), np.diag([.7, .5]))
    with pytest.raises(ValueError):
        NeighborAtlas.fit([])
    with pytest.raises(ValueError):
        NeighborAtlas(np.ones_like(atlas.probability))


@pytest.mark.parametrize("method", ["atlas", "smooth"])
def test_exact_constraints_and_change_of_coordinates(method):
    g, n = _geometry()
    w = separation_weights(g, n, method)
    x = np.column_stack((g.fractions, g.xyz*g.fractions[:, 2:], n))
    np.testing.assert_allclose(w @ x, np.eye(8)[0], atol=1.e-10)
    h = Geometry(g.fractions, g.xyz @ POSES[4]+[2., 7., 9.], g.planes)
    np.testing.assert_allclose(w, separation_weights(h, n, method), atol=1.e-10)
    expected = np.arange(8.)+.25
    assert float(w @ (x @ expected)) == pytest.approx(.25)


def test_only_empty_neighbor_may_be_removed():
    g, n = _geometry()
    n[:, 0] = 0.
    with pytest.raises(UnresolvedRegion, match="rank"):
        separation_weights(g, n)
    w = separation_weights(g, n, allow_empty=True)
    np.testing.assert_allclose(w @ n, [0., 0.], atol=1.e-10)
    n[:, 0] = 1.e-6*n[:, 1]
    n[:, 1] *= .9
    with pytest.raises(UnresolvedRegion, match="rank"):
        separation_weights(g, n, allow_empty=True)
    n[:] = 0.
    x = Geometry(np.tile([0., 0., 1.], (len(n), 1)), g.xyz, g.planes)
    with pytest.raises(UnresolvedRegion, match="rank"):
        separation_weights(x, n, allow_empty=True)


def test_nonzero_fields_unchanged_and_invalid_rejected():
    g, n = _geometry()
    np.testing.assert_array_equal(separation_weights(g, n), separation_weights(g, n, allow_empty=True))
    for invalid in (-n, np.ones_like(n), n*np.nan, n[:, 0]):
        with pytest.raises(ValueError):
            separation_weights(g, invalid)


def test_low_rank_pose_sets_are_unresolved():
    assert [frame_design(POSES[:n])["rank"] for n in (1, 2, 3, 5)] == [5, 9, 9, 10]
    near = Rotation.from_rotvec(.001*np.eye(3)).as_matrix()
    for r in (POSES[:2], POSES[:3], near):
        assert not frame_design(r)["identified"]
        with pytest.raises(UnresolvedRegion):
            separate_frames(np.zeros_like(r), r)
    with pytest.raises(ValueError):
        frame_design([-np.eye(3)])


def test_exact_joint_recovery_with_two_sides():
    np.testing.assert_allclose(BASIS.reshape(5, 9) @ BASIS.reshape(5, 9).T, np.eye(5), atol=1.e-12)
    a = .06*BASIS[:2]
    s = .09*BASIS[2:4]
    signal = POSES @ a[:, None] @ POSES.transpose(0, 2, 1)+s[:, None]
    res = separate_frames(signal, POSES, cross_validate=True)
    np.testing.assert_allclose(res.anatomy, a, atol=1.e-14)
    np.testing.assert_allclose(res.scanner, s, atol=1.e-14)
    np.testing.assert_allclose(res.prediction_error, [0., 0.], atol=1.e-14)
    np.testing.assert_allclose(amplitudes(res), [.06, .09])
    assert threshold_sources(amplitudes(res)) == "mixed"
    signal[:, 0] += np.eye(3)
    with pytest.raises(ValueError):
        separate_frames(signal, POSES)


def test_cross_validation_detects_inconsistent_pose():
    readings = POSES @ BASIS[3] @ POSES.transpose(0, 2, 1)
    readings[0] += BASIS[0]
    assert separate_frames(readings, POSES, cross_validate=True).prediction_error > .4
    with pytest.raises(ValueError):
        amplitudes(separate_frames(readings, POSES))


def test_fixed_calibration_order_and_ties():
    samples = {k: np.array(v)+np.arange(40)[:, None]*.001 for k, v in NOMINAL.items()}
    radii = calibrate_sources(samples, NOMINAL)
    for r in radii.values():
        assert r == pytest.approx(.036)
    assert set(source_set([.03, .03], NOMINAL, radii)) == {"mixed", "silent"}
    assert source_set([1., 1.], NOMINAL, radii) == ()
    assert source_set([.12, 0.], NOMINAL, radii) == ("anatomy",)
    with pytest.raises(UnresolvedRegion):
        calibrate_sources({"a": [[0., 0.]]}, {"a": (0., 0.)})
    with pytest.raises(ValueError):
        source_set([0., 0.], NOMINAL, {})


def test_region_projection_interior_and_boundary():
    region = AmplitudeRange()
    pairs = [[.06, .06], [.09, .03], [.01, .01], [.04, .08]]
    np.testing.assert_allclose(region.distance(pairs, "mixed"),
                               [0., 0., .03*np.sqrt(2.), 0.], atol=1.e-14)
    assert region.distance([[.09, .01]], "mixed")[0] == pytest.approx(.06/np.sqrt(10.))
    assert region.distance([[.10, .04]], "anatomy")[0] == pytest.approx(.04)
    assert region.distance([[0., 0.]], "scanner")[0] == pytest.approx(.08)
    with pytest.raises(ValueError):
        AmplitudeRange(minimum=.5, maximum=.5)
    with pytest.raises(ValueError):
        region.distance([[np.nan, 0.]], "mixed")


def test_range_calibration_and_uncertainty():
    region = AmplitudeRange()
    scores = {k: np.tile(NOMINAL[k], (40, 1)) for k in CLASSES}
    radii = region.calibrate(scores)
    for label in CLASSES:
        assert region.compatible(NOMINAL[label], radii) == (label,)
    assert region.compatible([.3, .6], radii) == ()
    assert len(region.compatible([.06, .06], {k: .1 for k in CLASSES})) > 1
    with pytest.raises(ValueError):
        region.compatible([0., 0.], dict(radii, anatomy=-.1))
    with pytest.raises(ValueError):
        region.calibrate({})


def test_incomplete_offsets_never_pass():
    rows = [{k: dict(missing=["superior"]) for k in ("prior", "atlas", "smooth", "two_modes")}] * 7
    report = spatial_summary(rows, 7)
    assert report["smooth"]["complete"] == 0 and not report["smooth"]["passed"]
    assert report["smooth"]["missing"] == dict(superior=7)
    with pytest.raises(ValueError):
        spatial_summary(rows, 8)
