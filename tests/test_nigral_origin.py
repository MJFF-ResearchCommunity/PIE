"""Mechanism controls for the directional source study."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pie.imaging.nigral_origin import (
    AngularShell, Geometry, angular_coefficients, exterior_modes, normalize_shell,
    posterior_repeat_score, transferred_power,
)
from pie.imaging.regional_signal import UnresolvedRegion


def fixture():
    rng = np.random.default_rng(557)
    x = rng.normal(size=(100, 3))
    f = np.eye(3)[np.repeat([0, 1, 2], [9, 8, 83])]
    f[18:24] = [.3, .2, .5]
    g = rng.normal(size=(3, 60))
    geom = Geometry(f, x, np.arange(len(x)) % 3)
    basis = np.zeros((3, 9))
    for i, ids in enumerate(((1, 3), (2, 6), (5, 7))):
        basis[i, list(ids)] = 1/np.sqrt(2)
    return geom, g/np.linalg.norm(g, axis=0), basis


def test_recover_trace_free_signal_and_rotate():
    geom, g, axes = fixture()
    tensor = (geom.fractions @ axes).reshape(-1, 3, 3)*.05
    y = .4+np.einsum("in,vij,jn->vn", g, tensor, g)
    for table in (g, -g):
        shell = AngularShell.fit(y, table)
        for a in (shell.full, shell.odd, shell.even):
            np.testing.assert_allclose(a, tensor.reshape(-1, 9), atol=1.e-13)
    r = Rotation.from_rotvec([1., 2., 3.]).as_matrix()
    result = angular_coefficients(y, r @ g).reshape(-1, 3, 3)
    np.testing.assert_allclose(result, r @ tensor @ r.T, atol=1.e-13)


def test_scale_and_invalid_tables():
    _, g, _ = fixture()
    y = np.abs(g)
    level = np.array([2., 7., 11.])[:, None]
    ref = np.array([[1., 4., 1.]])
    np.testing.assert_allclose(normalize_shell(y*level, ref*level), y)
    with pytest.raises(UnresolvedRegion):
        normalize_shell(y, 0.*level)
    with pytest.raises(ValueError):
        angular_coefficients(y, np.tile(g[:, :1], (1, len(g.T))))
    with pytest.raises(ValueError):
        AngularShell.fit(y, g[:, 1:])


def test_exterior_fit_is_local_and_signed_power_can_be_negative():
    geom, _, basis = fixture()
    y = geom.xyz @ basis
    before, _ = exterior_modes(y, geom, centered=True)
    y[~geom.zones["exterior"]] *= 5000.
    after, _ = exterior_modes(y, geom, centered=True)
    np.testing.assert_array_equal(before, after)
    train = AngularShell(y, y, y)
    u = np.broadcast_to(before, y.shape)
    test = AngularShell(y, u, -u)
    ans = transferred_power(train, geom, test, geom)
    for row in ans["zones"].values():
        assert row["mode"] == pytest.approx(-1.)
        assert row["total"] == pytest.approx(-1.)


def test_linear_exterior_does_not_leak_and_aligned_target_is_removed():
    geom, _, basis = fixture()
    out = geom.fractions[:, 2:]
    external = out*(geom.xyz[:, :2] @ basis[:2])
    target = geom.fractions[:, :1]*basis[2]
    remainder = geom.fractions[:, 1:2]*basis[0]
    for expected in (0., 1.):
        y = external+expected*target+remainder
        a = posterior_repeat_score(y, geom, y, geom)
        assert all(v == pytest.approx(expected) for v in a.values())
    y = external+geom.fractions[:, :1]*basis[0]
    ans = posterior_repeat_score(y, geom, y, geom)
    assert ans["raw"] == pytest.approx(1.)
    assert ans["two"] == pytest.approx(0.)


def test_symmetric_score_and_fixed_projection():
    geom, _, _ = fixture()
    a, b = np.random.default_rng(6).normal(size=(2, 100, 9))
    result = posterior_repeat_score(a, geom, b, geom)
    assert result == pytest.approx(posterior_repeat_score(b, geom, a, geom))
    w = geom.posterior_weights()
    for k, name in enumerate(("raw", "one", "two")):
        values = []
        for c in (a, b):
            v, _ = exterior_modes(c, geom, centered=False)
            p = np.eye(9)-v[:k].T @ v[:k]
            values.append((w @ a @ p) @ (w @ b @ p))
        assert result[name] == pytest.approx(np.mean(values))


def test_missing_and_ambiguous_support():
    geom, _, _ = fixture()
    empty = Geometry(np.tile([1., 0., 0.], (100, 1)), geom.xyz, geom.planes)
    with pytest.raises(UnresolvedRegion, match="outside_support"):
        exterior_modes(np.ones((100, 9)), empty, centered=True)
    with pytest.raises(UnresolvedRegion, match="ambiguous"):
        exterior_modes(np.ones((100, 9)), geom, centered=False)
    with pytest.raises(UnresolvedRegion, match="rank"):
        empty.posterior_weights()
    with pytest.raises(ValueError):
        Geometry(geom.fractions+.2, geom.xyz, geom.planes)


def test_disjoint_injection_and_known_magnitudes():
    from pie.imaging.origin_phantom import inject

    _, g, _ = fixture()
    e = np.eye(4)
    y = inject(e[0], e[1], e[2], 1.-e[0], g, g[:, :4], np.zeros((4, 60)))
    for name, magnitude in dict(blank=[0.]*4, target=[.12, 0., 0., 0.],
                                neighbor=[0., .22, .22, 0.], both=[.12, .22, .22, 0.],
                                complex_exterior=[0., .22, .22, .22]).items():
        norm = np.linalg.norm(angular_coefficients(y[name], g), axis=1)
        np.testing.assert_allclose(norm, magnitude, atol=1.e-12)
    with pytest.raises(ValueError):
        inject(e[0], e[1], e[2], np.ones(4), g, g[:, :4], np.zeros((4, 60)))


def test_missing_shift_retains_main_measurement_and_fails_advantage():
    from pie.imaging.origin_pairs import OFFSETS, OriginScan, bilateral, compare_sides
    from pie.imaging.origin_evidence import panel_summary

    geom, g, _ = fixture()
    y = np.random.default_rng(921).normal(size=(100, 60))
    scan = OriginScan(dict.fromkeys(OFFSETS, geom), {"high": AngularShell.fit(y, g)})
    row = compare_sides(scan, scan, "high")
    complete = bilateral([row, row])
    assert complete["advantage"] == pytest.approx(0.)
    first = complete["two"]
    row["scores"]["right"] = dict(failure="noise_gain")
    assert bilateral([row, row])["advantage"] is None
    assert bilateral([row, row])["two"] == first
    with pytest.raises(ValueError):
        bilateral([row])
    person = dict.fromkeys(("high", "low", "shuffled"), [row, row])
    report = panel_summary([person]*4, 4, .0016)
    assert not report["posterior_checks"]["coverage"] and not report["posterior_pass"]
    assert report["high"]["failures"]["shift_noise_gain"] == 8
    with pytest.raises(ValueError):
        panel_summary([person]*3, 4, .0016)


def test_fixed_filter_and_anatomical_direction_labels():
    from pie.imaging.origin_pairs import OFFSETS, fixed_filter, paired_location

    geom, _, _ = fixture()
    moved = Geometry(np.roll(geom.fractions, 17, axis=0), geom.xyz, geom.planes)
    a, b = np.random.default_rng(14).normal(size=(2, 100, 9))
    fields = dict.fromkeys(OFFSETS, geom)
    fields["left"] = moved
    scores = fixed_filter(a, fields, b, fields)
    w = moved.posterior_weights()
    r = []
    for data in (a, b):
        v = exterior_modes(data, geom, centered=False)[0]
        p = np.eye(9)-v.T @ v
        r.append((w @ a @ p) @ (w @ b @ p))
    assert scores["left"]["two"] == pytest.approx(np.mean(r))
    assert scores["left"]["two"] != pytest.approx(posterior_repeat_score(a, moved, b, moved)["two"])
    flipped = {**scores, "left": scores["right"], "right": scores["left"]}
    result = paired_location([scores, flipped])["two"]
    assert result["medial"] == pytest.approx(0.)
    assert result["lateral"] == pytest.approx(scores["center"]["two"]-np.mean(r))
    assert result["advantage"] == pytest.approx(result["lateral"]/6)
    bad = Geometry(moved.fractions, moved.xyz[::-1], moved.planes)
    with pytest.raises(ValueError, match="share native"):
        posterior_repeat_score(a, moved, b, moved, exterior=(bad, geom))


def test_spatial_control_incompleteness_is_not_negative_evidence():
    from pie.imaging.origin_pairs import OFFSETS, paired_location

    scores = {k: dict(raw=0., one=0., two=0.) for k in OFFSETS}
    broken = {**scores, "inferior": dict(failure="rank")}
    assert paired_location([scores, broken]) is None
    with pytest.raises(ValueError, match="displacements"):
        paired_location([scores, {}])
