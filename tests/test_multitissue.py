"""Known mixtures, data isolation, nuisance rejection and study accounting."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pie.imaging import regional_phantom as ph
from pie.imaging.multitissue import directional_contrast, multitissue_signal, shell_folds
from pie.imaging.multitissue_evidence import decisions, empirical, simulated
from pie.imaging.multitissue_experiment import METHODS, NEW, TractVariation
from pie.imaging.regional_signal import UnresolvedRegion
from validate_multitissue import run, verify_control


def example():
    # Pure endpoints fix all four response gauges. Mixed voxels test mass balance.
    rng = np.random.default_rng(751)
    mix = np.vstack((np.repeat(np.eye(4), 24, axis=0), rng.dirichlet([1.]*4, 80)))
    x = np.column_stack((mix[:, :2], mix[:, 2:].sum(1)))
    prior = SimpleNamespace(base=x, slopes=np.zeros((5, len(x), 3)), evaluate=lambda _: x)
    b, _ = ph.encoding()
    scene = ph.anatomy(9)
    curves = ph.curves(scene, 0, 90.)[0, [0, 2, 3, 4]]
    return prior, mix, curves, b


def test_rank_one_neighbor_partition_and_sign():
    prior, mix, curves, b = example()
    y = mix @ curves
    contrast, ratio = directional_contrast(y, b, prior.base[:, 2], noise_sd=.01)
    assert ratio > 1.25
    m = contrast.split(prior.base)
    np.testing.assert_allclose(m.sum(1), 1)
    np.testing.assert_array_equal(m[:, :2], prior.base[:, :2])
    assert m.min() >= 0
    np.testing.assert_allclose(np.sort(m[:, 2:], axis=1), np.sort(mix[:, 2:], axis=1), atol=1.e-12)
    flipped = replace(contrast, scores=-contrast.scores, low=-contrast.high, high=-contrast.low)
    np.testing.assert_allclose(flipped.split(prior.base), m[:, [0, 1, 3, 2]], atol=1.e-12)
    projected = contrast.project(y)
    np.testing.assert_allclose(projected[48], projected[72], atol=1.e-12)


@pytest.mark.parametrize("move", [False, True])
def test_pure_target_recovered_and_held_out_intensities_isolated(move):
    prior, mix, curves, b = example()
    perm = np.random.default_rng(832).permutation(len(b))
    y = (mix @ curves)[:, perm]
    b = b[perm]
    fit = multitissue_signal(prior, y, b, move=move)
    assert fit.active == 2
    np.testing.assert_allclose(fit.signal, curves[0, perm], atol=1.e-12)
    np.testing.assert_allclose(fit.weights @ mix, [[1., 0., 0., 0.]]*2, atol=1.e-12)
    test, train = shell_folds(b)
    assert not np.intersect1d(test, train).size
    assert sorted(b[test]) == sorted(b[train])
    altered = y.copy()
    altered[:, test] += np.random.default_rng(842).normal(size=(len(y), len(test)))
    changed = multitissue_signal(prior, altered, b, move=move, noise_sd=.01)
    baseline = multitissue_signal(prior, y, b, move=move, noise_sd=.01)
    np.testing.assert_array_equal(baseline.weights[0], changed.weights[0])
    np.testing.assert_array_equal(baseline.adjustments[0], changed.adjustments[0])
    assert baseline.strengths[0] == changed.strengths[0]
    assert not np.array_equal(changed.signal[test], baseline.signal[test])


def test_fold_local_noise_and_stationary_weak_signal():
    prior, mix, curves, b = example()
    y = mix @ curves
    a = multitissue_signal(prior, y, b)
    test, _ = shell_folds(b)
    y[:, test[b[test] == 0]] *= 1.e3
    second = multitissue_signal(prior, y, b)
    assert second.strengths[0] == a.strengths[0]
    assert second.active == 1
    curves[3] = curves[2]
    quiet = multitissue_signal(prior, mix @ curves, b)
    assert quiet.active == quiet.limits == 0
    np.testing.assert_array_equal(quiet.adjustments, 0.)
    np.testing.assert_allclose(quiet.signal, curves[0])


def test_bad_support_or_inputs_never_select_an_alternative_arm():
    prior, mix, curves, b = example()
    y = mix @ curves
    with pytest.raises(UnresolvedRegion, match="outside_support"):
        directional_contrast(y, b, np.zeros(len(y)), noise_sd=.035)
    with pytest.raises(ValueError):
        shell_folds([0, 0, 0, 35, 500])
    with pytest.raises(ValueError):
        multitissue_signal(prior, y[:, :-1], b)
    with pytest.raises(ValueError):
        multitissue_signal(prior, y, b, noise_sd=0.)
    with pytest.raises(ValueError):
        directional_contrast(y, b, np.full(len(y), np.nan), noise_sd=.03)
    y[:, b == 0] = 0
    with pytest.raises(UnresolvedRegion, match="scale"):
        multitissue_signal(prior, y, b)


def test_tract_geometry_changes_by_person_and_noise_by_visit():
    a, same, other = TractVariation(3, 0), TractVariation(3, 0), TractVariation(6, 0)
    np.testing.assert_array_equal(a.axes, same.axes)
    assert not np.allclose(a.axes, other.axes)
    assert not np.allclose(a.axes, a.rotation)
    assert a.index == 20003
    scene = ph.anatomy(30003)
    x, y = (a.responses(scene, k) for k in a.conditions)
    np.testing.assert_array_equal(x[:, :4], y[:, :4])
    np.testing.assert_array_equal(y[:, 2:4], y[:, 4:6])
    assert not np.allclose(x[:, 4:6], y[:, 4:6])
    assert a.noise(0).normal() == same.noise(0).normal() != a.noise(1).normal()


def test_missing_measurement_blocks_reliability_and_matched_claims():
    def row(x):
        return {name: dict(fraction=x, reason="ok", active=1, limits=0, boundary=False)
                for name in METHODS}

    rows = [[row(p), row(p)] for p in (.1, .1, .2, .2, .3, .3)]
    rows[1][1][NEW[0]].update(fraction=None, reason="tensor")
    out = empirical(rows, 3)
    main = out["methods"][NEW[0]]
    assert not main["passed"] and not out["improved"]
    assert main["absolute"]["n"] == 2 and main["folds"]["valid"] == 11
    assert main["folds"]["active"] == 12
    assert all(v["n"] == 2 for v in out["reductions"].values())


def test_decisions_keep_movement_separate_and_reject_unmatched_cases():
    metrics = dict(complete=100, **{k: dict(n=100, median=.5)
                                  for k in ("fraction", "target", "neighbor", "repeat")})
    paired = {k: {s: dict(n=100, low=.1, median=.3) for s in ("center", "fraction")}
              for k in METHODS[1:]}
    fake = dict(methods={k: metrics for k in NEW}, reductions=paired)
    paired["stationary"]["fraction"]["low"] = 0.
    assert decisions(fake)["passed"] and not decisions(fake)["movement_passed"]
    paired["fixed"]["fraction"]["n"] = 94
    assert not decisions(fake)["passed"]


def test_registration_and_controls_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        simulated([], "challenge")
    with pytest.raises(ValueError, match="Frozen"):
        verify_control([], "later")
    (tmp_path / "plan.md").write_text("changed")
    with pytest.raises(ValueError, match="registration"):
        run(tmp_path, repeats=tmp_path)
