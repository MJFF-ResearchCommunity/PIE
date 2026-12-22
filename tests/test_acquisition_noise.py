"""Acquisition-level noise estimates, leakage controls and null mechanisms."""
from pathlib import Path

import numpy as np
import pytest

from pie.imaging.acquisition_noise import (
    NoiseTemplate, assess_rf_off, block_summary, check_linkage, crossfit_profiles,
    evaluate_sessions, measure_profiles, rank_correlation, relative_sd, relative_signal,
    session_predictions, variance_components,
)
from pie.imaging.directional_noise import directional_noise_trials


def test_static_profile_has_no_variable_signal():
    static = np.tile(np.linspace(2, 5, 27), (12, 1))
    summary, _ = measure_profiles(static)
    assert summary["cv"] < 1.e-12
    assert summary["variance"]["location"] == pytest.approx(1.)
    assert not summary["checker"]["passed"]
    assert summary["checker"]["reduction"] is None
    assert variance_components(np.ones((2, 5)))["acquisition"] is None


def test_shared_gain_recovery():
    scales = np.linspace(.7, 1.35, 12)
    profile = np.linspace(2., 5., 27)
    y = np.outer(scales, profile)
    summary, detail = measure_profiles(y)
    for part in ("checker", "slab"):
        assert summary[part]["passed"]
        assert summary[part]["adaptive"]["median_error"] < 1.e-12
    np.testing.assert_allclose(y, detail["adaptive"])
    assert sum(variance_components(y).values()) == pytest.approx(1.)
    assert relative_sd(scales) == pytest.approx(summary["cv"])


def test_held_region_never_updates_its_prediction():
    g = np.arange(27) % 2
    y = np.random.default_rng(9).uniform(.2, 3., (20, 27))
    f, pred = crossfit_profiles(y, g)
    y[4, g == 1] *= 100
    f2, pred2 = crossfit_profiles(y, g)
    np.testing.assert_array_equal(f2[4], f[4])
    np.testing.assert_array_equal(pred2[4, g == 1], pred[4, g == 1])
    assert not np.allclose(pred2[4, g == 0], pred[4, g == 0])


def test_rayleigh_map_control():
    rng = np.random.default_rng(112)
    maps = rng.rayleigh(np.linspace(2., 6., 18), (24, 24, 18, 18))
    report, _ = assess_rf_off(maps)
    assert report["checker"]["passed"]
    assert report["checker"]["adaptive"]["median_error"] < .04
    maps[10, 10, 10, 0] = -1
    with pytest.raises(ValueError):
        assess_rf_off(maps)


def test_bad_profiles_and_template_masks():
    for bad in [np.ones((6, 26)), np.ones((4, 27)), np.zeros((6, 27)), np.full((6, 27), np.inf)]:
        with pytest.raises(ValueError):
            measure_profiles(bad)
    with pytest.raises(ValueError):
        crossfit_profiles(np.ones((8, 27)), np.ones(27, int))
    template = NoiseTemplate.fit(np.ones((7, 4)))
    for mask in [[1, 1, 0, 0], [True]*4, [False]*3+[True]]:
        with pytest.raises(ValueError):
            template.predict([1, 1], mask)


def test_session_confounding():
    sessions = np.repeat(np.arange(8), 4)
    x = np.exp(sessions+.01*np.tile(np.arange(4), 8))
    y = np.exp(sessions-.01*np.tile(np.arange(4), 8))
    metrics = check_linkage(x, y, sessions)
    assert metrics["overall"] > .90 and metrics["within"] < -.9
    assert rank_correlation(np.ones(5), np.arange(5)) is None
    assert block_summary(x, sessions)["first_to_last"] == pytest.approx(np.expm1(.03))
    with pytest.raises(ValueError):
        block_summary(x[:-1], sessions[:-1])


def test_oracle_and_adaptive_share_observations():
    x = np.linspace(.4, 1.6, 8)
    out, rows = directional_noise_trials(x, x, repeats=2)
    assert out["all"]["known"] == out["all"]["adaptive"]
    assert out["all"]["trials"] == 16 and out["high"]["trials"] == 4
    assert rows == directional_noise_trials(x, x, repeats=2)[1]
    with pytest.raises(ValueError):
        directional_noise_trials(x, x[:-1])


def test_held_session_excludes_all_outcomes():
    x = np.random.default_rng(200).uniform(.5, 1.5, (12, 4))
    protocol = np.repeat([1, 2], 6)
    y = x*protocol[:, None]*np.arange(1, 5)
    score, _ = evaluate_sessions(y, x, protocol)
    assert score["passed"] and score["improved"] == len(y)
    frozen, predicted = session_predictions(y, x, protocol)
    np.testing.assert_allclose(predicted, y, rtol=1.e-12)
    y[0] *= 100.
    f2, p2 = session_predictions(y, x, protocol)
    np.testing.assert_array_equal(frozen[0], f2[0])
    np.testing.assert_array_equal(predicted[0], p2[0])
    np.testing.assert_array_equal(predicted[6:], p2[6:])
    assert not np.allclose(predicted[1], p2[1])
    with pytest.raises(ValueError):
        session_predictions(y[:8], x[:8], protocol[:8])
    with pytest.raises(ValueError):
        session_predictions(y, x[:, :-1], protocol)


def test_common_scale_cancels():
    s = np.arange(1, 12)*3.3
    n = np.linspace(.5, 3., len(s))
    factor = np.geomspace(1.e-4, 1.e4, len(s))
    np.testing.assert_allclose(relative_signal(s, n), relative_signal(s*factor, n*factor))
    for bad in (n[:-1], n*0., n[:, None]):
        with pytest.raises(ValueError):
            relative_signal(s, bad)


def test_block_foreground_and_incomplete_schedule(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from validate_block_noise import baseline_means, summarize

    data = np.zeros((10, 10, 10, 2))
    data[1:7, 1:7, 1:7] = [20., 25.]
    data[9, 9, 9] = [21., 30.]
    data[1, 3, 4, 1] = 60.
    np.testing.assert_array_equal(baseline_means(data), [20., 25.])
    with pytest.raises(ValueError):
        baseline_means(np.zeros_like(data))
    blocks = [dict(session=i//4+1, median_snr=25., b=[0, 500], schedule=i > 0)
              for i in range(72)]
    summary = summarize(blocks)
    assert summary["schedule_passes"] == 71 and "ordinal" not in summary
    assert summary["snr"]["sessions"] == 18


def test_registered_input_table_checks_prior_filename_and_hash(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import validate_noise_variation as validation

    path = tmp_path/"noise_records.json"
    plan = tmp_path/"plan.md"
    path.write_bytes(b"input")
    sha = validation.signature(path)
    plan.write_text(f"| Previous noise_records.json | {sha} |")
    monkeypatch.setattr(validation, "PLAN", validation.signature(plan))
    assert validation.verify(tmp_path, [path]) == {path.name: sha}
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed input"):
        validation.verify(tmp_path, [path])
    plan.write_text("new plan")
    with pytest.raises(ValueError, match="Analysis plan changed"):
        validation.verify(tmp_path, [path])
