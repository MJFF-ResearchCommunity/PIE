"""Spatial localization, orientation equivariance and withheld peak controls."""
import nibabel as nib
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pie.imaging.head_rotation import (
    anatomy_axes, classify_pair, frame_similarity, head_rotation, held_seconds, separated_design,
)
from pie.imaging.qsm_tract import (
    geometry, overlap, qsm_values, robust_weights, tract_response, transfer_mask,
)
from pie.imaging.rotation_phantom import Background, pose_challenge, pose_grid
from pie.imaging.signal_map import (
    NativeVolume, angular_basis, locate, paired_field, peak_metrics, repeat_fields, sphere,
)
from pie.imaging.regional_signal import UnresolvedRegion


def case(angle=0):
    grid = np.diag([2., 2., 2., 1.])
    grid[:3, 3] = [-10., -10., -10.]
    pts = 2*np.indices((11,)*3).reshape(3, -1).T-10.
    g = np.random.default_rng(7).normal(size=(3, 60))
    g /= np.linalg.norm(g, axis=0)
    band = np.linalg.norm(pts, axis=1) >= 7.
    x, y, z = g
    bump = np.exp(-np.sum((pts-[2., 0., -2.])**2, axis=1)/6.)
    signal = .4+.2*np.outer(bump, x*y)
    signal += .1*np.outer(band, y*z)+.008*np.outer(band*pts[:, 0], x*z)
    return NativeVolume((11,)*3, grid, signal, Rotation.from_rotvec([angle, 0., 0.]).as_matrix() @ g)


def test_anchor_and_unsupported_locations():
    v = case()
    np.testing.assert_allclose(v.center, [0.]*3)
    np.testing.assert_allclose(v.sample(v.xyz[:, 1], sphere()), sphere()[:, 1])
    np.testing.assert_allclose(v.kernel(sphere()) @ np.ones(len(v.xyz)), 1.)
    with pytest.raises(UnresolvedRegion):
        v.kernel([[0., 0., -11.]])
    with pytest.raises(ValueError):
        v.sample(np.full(len(v.xyz), np.nan), sphere())
    with pytest.raises(UnresolvedRegion):
        angular_basis(np.ones((27, 9)))


def test_peak_recovery_and_frame_rotation():
    primary = None
    for angle in (0., .76):
        v = case(angle)
        anchor, points, maps = repeat_fields([v, v], [2., 0., -2.], [120, 121])
        field = maps["primary"]
        if primary is not None:
            np.testing.assert_allclose(primary, field, atol=1.e-12)
        primary = field
        p, _ = locate(field[:, :-1], points)
        np.testing.assert_allclose(p, [[2., 0., -2.]]*2, atol=.5)
        f = np.tile([1., 0., 0.], (len(v.xyz), 1))
        row = peak_metrics(field, anchor, points, p[0], 0, [v, v], [f, f])
        assert row["posterior"] == 2 and row["outside"] == 0 and row["held"] > row["sphere"]


def test_cross_held_no_peak_selection_leak():
    xyz = np.eye(3)
    vals = np.array([[8., 1., 0.], [0., .4, .3]])
    points, held = locate(vals, xyz)
    np.testing.assert_array_equal(points, xyz[:2])
    np.testing.assert_array_equal(held, [0., 1.])
    vals[1, 2] = 1000.
    changed, new = locate(vals, xyz)
    np.testing.assert_array_equal(changed[0], points[0])
    assert new[0] == held[0] and new[1] == 0.
    with pytest.raises(UnresolvedRegion):
        locate(np.ones((2, 3)), xyz)
    with pytest.raises(ValueError):
        locate(vals*np.nan, xyz)


def test_field_projects_same_modes_on_both_scans():
    rng = np.random.default_rng(45)
    a, b = rng.normal(size=(2, 50, 9))
    u, v = [angular_basis(z) for z in (a, b)]
    expected = np.zeros(50)
    for basis in (u, v):
        p = np.eye(9)-basis.T @ basis
        expected += .5*((a @ p)*(b @ p)).sum(axis=1)
    np.testing.assert_allclose(expected, paired_field(a, b, [u, v]))
    with pytest.raises(ValueError):
        paired_field(a, b, [u, 3*v])



def test_mask_moves_in_world_millimeters():
    a = np.diag([-1.5, 2., 1., 1.])
    mask = np.zeros((7, 7, 7), bool)
    mask[3, 3, 3] = True
    np.testing.assert_array_equal(transfer_mask(mask, a, mask.shape, a), mask)
    moved = transfer_mask(mask, a, mask.shape, a, (3., 0., 0.))
    assert moved[1, 3, 3] and moved.sum() == 1
    assert overlap(mask, moved, a) == dict(dice=0., distance=3.)
    np.testing.assert_allclose(qsm_values(mask, a, [[3.5, 3., 3.]], a), [.5])
    with pytest.raises(UnresolvedRegion):
        qsm_values(mask, a, [[9., 3., 3.]], a)


def test_conflicting_registered_geometry():
    img = nib.Nifti1Image(np.ones((3, 3, 3)), np.eye(4))
    with pytest.raises(ValueError):
        geometry(img)
    img.header.set_xyzt_units('mm')
    geometry(img)
    img.set_qform(np.diag([1., 1., 2., 1.]), code=1)
    with pytest.raises(ValueError):
        geometry(img)


def test_scaling_susceptibility():
    x = np.array([1., 3., 2., 1.5, 900.])
    w = robust_weights(x)
    np.testing.assert_allclose(w, robust_weights(100*x-15))
    assert w.sum() == pytest.approx(1.) and w[-1] < 1.e-5
    with pytest.raises(UnresolvedRegion):
        robust_weights(np.ones(80))


def test_tract_angular_concordance_and_minimum_support():
    g = case().vectors
    signal = np.tile(.4+.2*g[0]*g[1], (25, 1))
    score, ref = tract_response(signal, g, np.ones(25)/25)
    assert score["passed"] and score["odd_even"] == pytest.approx(1.)
    poor, _ = tract_response(signal, g, np.eye(25)[0], ref)
    assert poor["cosine"] == pytest.approx(1.) and not poor["passed"]
    reverse, _ = tract_response(.8-signal, g, np.ones(25)/25, ref)
    assert reverse["cosine"] == pytest.approx(-1.) and not reverse["passed"]


def test_ras_gradient_inversion_and_controlled_design():
    g = case().vectors
    d = np.diag([-1., -1., 1.])
    r = Rotation.from_rotvec([.12, -.45, .7]).as_matrix()
    recovered = anatomy_axes(r @ g, [d @ r @ d]*g.shape[1])
    np.testing.assert_allclose(recovered, g, atol=1.e-13)
    design = separated_design([g, g], [g, g])["poses"]
    assert design["0"]["relative_rms"][1] == 0.
    assert design["25"]["relative_rms"][1] > design["15"]["relative_rms"][1] > .2


def test_sampling_grid_holds_pivot_fixed():
    c = np.array([2., 3., 1.])
    grid = pose_grid(np.eye(4), c, 90.)
    np.testing.assert_allclose(grid @ np.r_[c, 1.], np.r_[c, 1.])
    np.testing.assert_allclose(grid @ [3., 3., 1., 1.], [2., 2., 1., 1.])


def test_separate_angular_frames_and_abstain():
    a, r = np.diag([.2, -.2, 0.]), head_rotation(25)
    assert classify_pair([frame_similarity(a, r @ a @ r.T, r)]*2) == "anatomy"
    assert classify_pair([frame_similarity(a, a, r)]*2) == "scanner"
    assert classify_pair([frame_similarity(a, a, np.eye(3))]*2) == "unresolved"
    assert classify_pair([frame_similarity(a, a*0, r)]*2) == "unresolved"
    assert classify_pair([dict(failure="excluded")]*2) == "missing"


def test_stability_requires_uninterrupted_hold():
    poses = [np.eye(3)]*5+[head_rotation(20)]*17+[head_rotation(25)]*7
    assert held_seconds(poses) == dict(displaced=24, stable=17)
    assert held_seconds(poses[:5]) == dict(displaced=0, stable=0)
    with pytest.raises(ValueError):
        held_seconds(poses[:4])


def test_reject_invalid_nuisance_and_pose_settings():
    with pytest.raises(ValueError):
        Background(noise=-.01)
    with pytest.raises(ValueError):
        Background(exterior=np.nan)
    with pytest.raises(ValueError):
        pose_challenge(0, None, None, {}, angles=(25, 25))
