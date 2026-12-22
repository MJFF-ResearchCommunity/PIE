"""Known-answer tests for joint localization, uncertainty and multi-view inference."""
from types import SimpleNamespace

import numpy as np
import pytest

from pie.imaging import regional_phantom as ph
from pie.imaging.joint_evidence import CALIBRATION, EVALUATION, calibrate, contrast
from pie.imaging.joint_experiment import trial
from pie.imaging.region_uncertainty import fraction_interval, interval_multiplier, robust_weights
from pie.imaging.regional_joint import AnatomicalPrior, joint_signal, profile_anatomy
from pie.imaging.regional_signal import UnresolvedRegion, tissue_weights
from pie.imaging.tissue_reconstruction import TissueReconstruction


def model():
    a = np.linspace(.15, .85, 40)
    base = np.stack([a, 1.-a], 1)
    slopes = np.zeros((5, 40, 2))
    slopes[0] = np.outer(.08*np.cos(5*np.pi*a), [1., -1.])
    slopes[3] = np.outer(.3*np.sin(4*np.pi*a), [1., -1.])
    slopes[4] = np.outer(np.linspace(-.25, .25, 40), [1., -1.])
    def evaluate(delta):
        return base+np.tensordot(delta, slopes[:4], axes=1)
    return SimpleNamespace(base=base, slopes=slopes, evaluate=evaluate)


def test_localization_sign_bounds_and_null():
    prior = model()
    b = np.array([[1., 1.2, .6], [.2, .4, .3]])
    fit = profile_anatomy(prior, prior.evaluate([.35, 0, 0, .03]) @ b, noise_sd=.001)
    np.testing.assert_allclose(fit.delta, [.35, 0, 0, .03], atol=.015)
    same = profile_anatomy(prior, np.ones((40, 6)), noise_sd=.02)
    np.testing.assert_allclose(same.delta, 0, atol=1.e-10)
    moved = profile_anatomy(prior, prior.evaluate([2., 0., 0., 0.]) @ b, noise_sd=.001)
    assert moved.limited and np.linalg.norm(moved.delta[:3]) == pytest.approx(1.25)


@pytest.mark.parametrize("uncertain", [True, False])
def test_held_out_values_do_not_change_own_spatial_correction(uncertain):
    prior = model()
    y = prior.base @ np.random.default_rng(44).uniform(.3, 1., (2, 16))
    first = joint_signal(prior, y, noise_sd=.02, uncertain=uncertain)
    y[:, ::2] += prior.slopes[0, :, :1]*.3
    second = joint_signal(prior, y, noise_sd=.02, uncertain=uncertain)
    np.testing.assert_array_equal(first.adjustments[0], second.adjustments[0])
    assert not np.allclose(first.adjustments[1], second.adjustments[1])


def test_covariance_compression_matches_explicit_gls():
    p = model()
    rng = np.random.default_rng(3)
    responses = rng.normal(size=(2, 17))
    x, sigma = p.base, .03
    c = sigma**2*np.eye(len(x))
    for derivative, scale in zip(p.slopes, [.24, .24, .24, .025, .12]):
        jac = scale*derivative @ responses
        c += jac @ jac.T/17
    w, s = robust_weights(x, responses, p.slopes, noise_sd=sigma)
    direct = np.linalg.solve(c, x)
    expected = direct @ np.linalg.solve(x.T @ direct, [1., 0.])
    np.testing.assert_allclose(w, expected, atol=1.e-11)
    assert s == pytest.approx(np.sqrt(w @ c @ w))
    assert w @ c @ w <= tissue_weights(x) @ c @ tissue_weights(x)+1.e-12


def test_absent_geometric_variation_reduces_to_ols():
    p = model()
    w, sd = robust_weights(p.base, np.ones((2, 8)), p.slopes*0, noise_sd=.04)
    np.testing.assert_allclose(w, tissue_weights(p.base), atol=1.e-12)
    assert sd == pytest.approx(.04*np.linalg.norm(w))


def test_spatial_class_lookup_and_degenerate_design():
    with pytest.raises(ValueError):
        AnatomicalPrior(np.zeros((8, 3)), np.eye(3), lambda pts, d: np.zeros((8, 1), int))
    bad = AnatomicalPrior(np.zeros((8, 3)), np.eye(3),
                          lambda pts, d: np.zeros(pts.shape[:2], int))
    with pytest.raises(UnresolvedRegion):
        profile_anatomy(bad, np.ones((8, 4)), noise_sd=.04)


def test_quantile_groups_and_missing_scores():
    y = np.zeros(64)
    x = np.stack([np.zeros(64), np.arange(64)/100], axis=1)
    s = np.full_like(x, .01)
    assert interval_multiplier(y, x, s) == pytest.approx(61.)
    x[:2] = np.nan
    assert interval_multiplier(y, x, s) == pytest.approx(63.)
    x[2] = np.nan
    with pytest.raises(UnresolvedRegion):
        interval_multiplier(y, x, s)
    with pytest.raises(UnresolvedRegion):
        interval_multiplier(y[:8], x[:8], s[:8])


def test_clipped_interval_and_invalid_scale():
    assert fraction_interval(.05, .1, 2.) == (0., .25)
    assert fraction_interval(.8, .2, 2.) == (.4, 1.)
    with pytest.raises(ValueError):
        fraction_interval(.1, -1., .4)


def test_group_ids_and_no_reordering():
    assert not set(CALIBRATION).intersection(EVALUATION)
    rows = [dict(case=i, position=j, condition="routine", truth=.25,
                 methods={"robust": [dict(f=.27, sd=.01)]*5}) for i in CALIBRATION for j in range(2)]
    assert calibrate(rows)["multiplier"] == pytest.approx(2.)
    for other in (rows[:-1], rows[::-1], [dict(r, case=r["case"]+1000) for r in rows]):
        with pytest.raises(ValueError):
            calibrate(other)
    assert contrast(np.ones(64), np.zeros(64))["adjusted"] == [1., 1.]


def test_joint_reconstruction_matches_full_design():
    rng = np.random.default_rng(24)
    x = rng.dirichlet([.4, .6, .3], size=27)
    h = rng.dirichlet(np.ones(12), size=27)
    t = rng.dirichlet(np.ones(12))
    y = rng.normal(size=(27, 5))
    matrix = np.column_stack([x, h])
    penalty = np.diag([0.]*3+[.012]*12)
    coeff = np.linalg.solve(matrix.T @ matrix+penalty, matrix.T @ y)
    w = TissueReconstruction(h).weights(x, t)
    np.testing.assert_allclose(w @ y, coeff[0]+t @ coeff[3:], atol=1.e-11)
    np.testing.assert_allclose(w @ x, [1., 0., 0.], atol=1.e-11)


@pytest.mark.parametrize("family", ["joint", "robust", "rotation"])
def test_experiment_contract_on_nonpanel_case(family):
    case = 9501
    assert case not in CALIBRATION+EVALUATION
    row = trial(case, 1, 0, family)
    assert row["truth"] == ph.anatomy(case).fraction
    for states in row["methods"].values():
        assert len(states) == 5
        assert all(s["status"] == "ok" for s in states)
        assert np.isfinite(states[0]["signal"])
        assert states[3]["f"] != states[1]["f"]


@pytest.mark.parametrize("condition,radius", [(0, 0.), (1, .5), (2, 1.)])
def test_translation_equivariance_and_legacy_center(condition, radius):
    from dataclasses import replace

    shift = np.array([1.2, -.8, .4])
    raw = ph.anatomy(9511)
    estimate = ph.estimated_geometry(raw, 9511, condition)
    moved = ph.estimated_geometry(replace(raw, center=shift), 9511, condition)
    previous = ph.stream(9511, 2).normal(size=3)
    np.testing.assert_array_equal(estimate.center, radius*previous/np.linalg.norm(previous))
    np.testing.assert_allclose(moved.center, estimate.center+shift, atol=1.e-14)
    assert np.linalg.norm(moved.center-shift) == pytest.approx(radius)
    np.testing.assert_array_equal(moved.radii, estimate.radii)


def test_independent_panels():
    from pie.imaging.joint_evidence import PANELS

    ids = [i for pair in PANELS.values() for group in pair for i in group]
    assert len(set(ids)) == len(ids) == 256
    assert not set(ids).intersection(range(48))


def test_interval_scoring_counts_joint_misses_and_failed_positions():
    from pie.imaging.joint_evidence import _metrics

    base = dict(status="ok", f=.3, sd=.05, signal=.01, center=.1, limited=0)
    records = [dict(truth=.3, methods={"a": [base.copy() for _ in range(5)]}) for i in range(128)]
    for i in (0, 1, 4):
        records[i]["methods"]["a"][0]["f"] = .5
    records[-1]["methods"]["a"][0] = dict(status="tensor")
    report, losses = _metrics(records, "a", 2.)
    assert report["covered"] == 124 and report["both"] == 61
    assert report["complete"] == 63 and report["intervals"] == 127
    assert losses["score"][0] == pytest.approx(420.)
    assert losses["score"][1] == pytest.approx(20.)
    assert losses["score"][-1] == 4100.
    assert losses["fraction"][-1] == 50.
    assert losses["repeat"][-1] == 100.
    assert losses["width"][-1] == pytest.approx(60.)


def test_calibration_requires_panel_and_original_measurements(tmp_path):
    import hashlib
    import json
    from pathlib import Path
    import shutil

    from simulate_joint_signal import run

    registration = tmp_path/"release/registration"
    registration.mkdir(parents=True)
    root = Path(__file__).resolve().parents[1]
    for name in ("plan.md", "correction.md"):
        shutil.copyfile(root/"documentation/research/joint_signal"/name, registration/name)
    data = tmp_path/"primary"
    data.mkdir()
    lock = data/"calibration.json"
    lock.write_text(json.dumps(dict(panel="original", records_sha256="0"*64)))
    (data/"calibration_records.json").write_text("[]")
    with pytest.raises(ValueError, match="frozen calibration"):
        run(tmp_path, "robust", calibration_digest="unknown")
    with pytest.raises(ValueError, match="records changed"):
        run(tmp_path, "robust", calibration_digest=hashlib.sha256(lock.read_bytes()).hexdigest())
