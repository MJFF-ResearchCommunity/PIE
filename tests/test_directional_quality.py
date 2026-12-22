"""Known answers for angular prediction and training isolation."""
from types import SimpleNamespace

import numpy as np
import pytest

from pie.imaging import regional_phantom as ph
from pie.imaging.directional_evidence import simulation_report
from pie.imaging.directional_observations import injection_test
from pie.imaging.directional_quality import angular_test, leave_one_out, shell_quality, tissue_test
from pie.imaging.directional_training import DirectionalRule
from pie.imaging.multitissue import multitissue_signal, shell_folds
from pie.imaging.regional_signal import UnresolvedRegion
from validate_directional_quality import run


def test_prediction_equals_direct_leave_one_out_and_rotations():
    g = ph.encoding()[1][:, -32:]
    rng = np.random.default_rng(41)
    y = rng.normal(size=(4, 32))
    x = np.column_stack((np.ones(32), np.einsum("ik,jk->kij", g, g).reshape(32, 9)))
    penalty = .25*np.eye(10)
    penalty[0, 0] = 0.
    errors = []
    for j in range(32):
        take = np.arange(32) != j
        p = np.linalg.solve(x[take].T @ x[take]+penalty, x[take].T @ y[:, take].T)
        errors.append(y[:, j]-x[j] @ p)
    op = leave_one_out(g)
    np.testing.assert_allclose(y @ op.T, np.array(errors).T, atol=1.e-12)
    np.testing.assert_allclose(op.diagonal(), 1.)
    np.testing.assert_allclose(op.sum(1), 0., atol=1.e-12)
    signs = rng.choice([-1., 1.], size=32)
    np.testing.assert_allclose(op, leave_one_out(ph.anatomy(103).rotation @ (g*signs)), atol=1.e-12)


def test_gram_permutation_matches_explicit_column_reassignment():
    g = ph.encoding()[1][:, -32:]
    y = np.random.default_rng(13).normal(size=(40, 32))
    test = angular_test(y, g, seed=23)
    e = leave_one_out(g)
    loss = np.sum((y @ e.T)**2)
    permutations = np.random.default_rng(23).permuted(np.tile(np.arange(32), (99, 1)), axis=1)
    null = [np.sum((y[:, perm] @ e.T)**2) for perm in permutations]
    assert test.pvalue == (1+np.sum(null <= loss))/100
    assert not angular_test(np.ones_like(y), g, seed=23).supported


def test_plane_common_artifact_and_relative_tissue_effect():
    g = ph.encoding()[1][:, -32:]
    z = np.repeat(np.arange(5), 40)
    y = .6-.25*np.outer(z == 3, g[0]**2)
    ones = np.ones(len(z))
    assert not tissue_test(y, g, z, ones, ones, seed=99).supported
    y -= .2*np.outer(np.arange(len(z)) % 2, g[1]**2)
    assert tissue_test(y, g, z, ones, ones, seed=99).supported
    with pytest.raises(UnresolvedRegion):
        tissue_test(y, g, z, np.zeros_like(ones), ones, seed=99)


def test_direction_scale_and_dropout_preserve_inputs():
    g = ph.encoding()[1][:, -32:]
    rng = np.random.default_rng(391)
    planes = np.repeat([30, 31, 32, 33, 34], 49)
    y = rng.normal(.45, .01, (245, 32))
    y[planes == 33, 4] *= .4
    y[:, 6] += rng.normal(0., .15, len(planes))
    initial = y.copy()
    info = shell_quality(y, g, planes, baseline=1.)
    assert info.flagged[3, 4] and info.weights()[4] == .25
    assert np.argmax(info.dispersion) == 6 and info.weights()[6] == .25
    scaled = shell_quality(500*y, g, planes, baseline=500.)
    np.testing.assert_allclose(scaled.dispersion, info.dispersion)
    np.testing.assert_array_equal(scaled.flagged, info.flagged)
    injection_test(y, g, planes, 1., info, (71,))
    np.testing.assert_array_equal(y, initial)


@pytest.mark.parametrize("weighted", [False, True])
def test_held_out_frame_cannot_change_own_weight(weighted):
    b, g = ph.encoding()
    planes = np.repeat(np.arange(5), 48)
    design = np.repeat(np.eye(3), [32, 32, 176], axis=0)
    prior = SimpleNamespace(base=design, slopes=np.zeros((5, 240, 3)), evaluate=lambda _: design)
    signal = design @ ph.curves(ph.anatomy(10), 0, 90.)[0, [0, 2, 4]]
    signal[64::2] = ph.curves(ph.anatomy(10), 0, 90.)[0, 2]
    signal += np.random.default_rng(24).normal(0., .01, signal.shape)
    rule = DirectionalRule(b, g, planes, (101,), weighted=weighted)
    initial = multitissue_signal(prior, signal, b, quality=rule)
    assert initial.active == 2
    test, _ = shell_folds(b)
    signal[:, test] *= 3.
    after = multitissue_signal(prior, signal, b, quality=rule)
    np.testing.assert_array_equal(after.weights[0], initial.weights[0])
    np.testing.assert_allclose(after.signal[test], initial.signal[test]*3.)
    assert after.selected[0] == initial.selected[0]


def test_fail_closed_for_invalid_design_or_rules(tmp_path):
    with pytest.raises(ValueError, match="independent"):
        leave_one_out(np.tile([[1.], [0.], [0.]], (1, 20)))
    with pytest.raises(ValueError, match="unit"):
        leave_one_out(np.ones((3, 20)))
    with pytest.raises(ValueError):
        simulation_report([])
    (tmp_path / "plan.md").write_text("modified")
    with pytest.raises(ValueError, match="registration"):
        run(tmp_path, simulation=True)


def test_control_uses_native_baseline_precision():
    from pie.imaging.directional_training import compare_quality

    class Checked(Exception):
        pass

    class Control:
        b = np.array([0., 0., 0., 500.])

        @staticmethod
        def measure_scan(data, scale):
            reference = np.median(data[:, :3])
            assert type(scale) is type(reference)
            assert .035*scale == .035*reference
            raise Checked

    for dtype in (np.float32, np.float64):
        y = np.full((6, 4), 707.853, dtype=dtype)
        with pytest.raises(Checked):
            compare_quality(Control(), y, np.arange(6), (1,))
