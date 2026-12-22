"""Synthetic checks for native shell, noise and repeat analysis."""
import numpy as np
import pytest

from pie.imaging.robust_water import fit_robust_water, fit_single_reference_water
from pie.imaging.water_noise import overlapping_estimates, patch_noise, regional_noise
from pie.imaging.water_shells import arm_report, region_result, shell_pair
from pie.imaging.water_signal import magnitude_response


def example():
    b = np.r_[0., np.repeat([500., 1500.], 15)]
    v = np.random.default_rng(12).normal(size=(3, len(b)))
    v /= np.linalg.norm(v, axis=0)
    v[:, 0] = 0
    y = 900 * (.33 * np.exp(-.003 * b) + .67 * np.exp(-.001 * b * (np.array([1.4, .6, .4]) @ v**2)))
    return b, v, y[None]


@pytest.mark.parametrize("sigma", [0., 45., 80.])
def test_explicit_single_reference_only(sigma):
    b, v, y = example()
    target = magnitude_response(y, sigma)[0] if sigma else y
    with pytest.raises(ValueError, match="three baseline"):
        fit_robust_water(target, b, v)
    result = fit_single_reference_water(target, b, v, sigma=sigma)
    assert result["physical"].all()
    assert result["f"][0] == pytest.approx(.33, abs=1.e-7)
    assert result["s0"][0] == pytest.approx(900.)
    assert np.allclose(result["tissue_elements"][0, :3], [.0014, .0006, .0004])
    scaled = fit_single_reference_water(3 * target, b, v, sigma=3 * sigma)
    assert np.allclose(scaled["f"], result["f"])


@pytest.mark.parametrize("error", ["direction", "rank", "insufficient", "nominal", "two", "high", "none"])
def test_reference_protocol_rejections(error):
    b, v, y = example()
    if error == "direction":
        v[0, 0] = 1
    if error == "rank":
        v[:, 1:16] = v[:, 1:2]
    if error == "insufficient":
        b[-4:] = 500
    if error == "nominal":
        b[0] = 5
    if error == "two":
        b[1], v[:, 1] = 0, 0
    if error == "high":
        b[-1] = 4000
    if error == "none":
        b[0] = 500
    with pytest.raises(ValueError):
        fit_single_reference_water(y, b, v, sigma=0)


def test_invalid_signal_and_scale_no_imputation():
    b, v, y = example()
    for sigma in (-1, np.nan, np.inf):
        with pytest.raises(ValueError):
            fit_single_reference_water(y, b, v, sigma=sigma)
    y[0, 2] = 0.
    result = fit_single_reference_water(y, b, v, sigma=0)
    assert not result["physical"].any() and np.isnan(result["f"]).all()


def test_known_noise_and_rank():
    rng = np.random.default_rng(137)
    scales = []
    for _ in range(50):
        data = rng.normal(200, 3., (125, 31)) + np.arange(125)[:, None]
        sd, rank = patch_noise(data)
        assert 1 < rank < 31
        scales.append(sd)
    assert np.median(scales) == pytest.approx(3., rel=.05)
    for bad in (np.ones((125, 31)), data[:30], data * np.nan, data[:, 0]):
        with pytest.raises(ValueError):
            patch_noise(bad)


def test_noise_control_vs_dipy_and_locality():
    dipy = pytest.importorskip("dipy.denoise.localpca")
    data = np.random.default_rng(52).normal(100., 3., (11, 11, 11, 31))
    mask = np.zeros(data.shape[:3], bool)
    mask[5, 5, 5] = True
    diag = regional_noise(data, mask, native=True)
    _, direct = dipy.mppca(data[3:8, 3:8, 3:8], patch_radius=2, return_sigma=True)
    assert diag["sigma"] == pytest.approx(direct[2, 2, 2], rel=1.e-9)
    mask[6, 6, 6] = True
    denoised, pooled = overlapping_estimates(data, mask, native=True)
    full, scale = dipy.mppca(data, patch_radius=2, return_sigma=True)
    assert np.allclose(denoised, full[mask]) and np.allclose(pooled, scale[mask])
    data[0] = np.nan
    assert np.allclose(overlapping_estimates(data, mask, native=True)[0], denoised)


@pytest.mark.parametrize("method", [regional_noise, overlapping_estimates])
def test_patch_guards(method):
    data = np.ones((9, 9, 9, 31))
    mask = np.zeros(data.shape[:3], bool)
    mask[4, 4, 4] = True
    for bad, native in ((mask, False), (mask, True), (~mask, True), (mask.astype(int), True),
                        (mask[:8], True), (np.zeros_like(mask), True)):
        with pytest.raises(ValueError):
            method(data, bad, native=native)


def test_bilateral_shell_agreement_never_drops_a_failure():
    b, v, y = example()
    indices = np.r_[0, 0, np.arange(len(b))]
    sides = np.repeat([1, 2], 3)
    args = (np.tile(y[:, indices], (6, 1)), b[indices], v[:, indices], sides)
    with pytest.raises(ValueError, match="Acquired"):
        shell_pair(*args, (500, 1400), references=3, directions=15)
    est = shell_pair(*args, (500, 1500), references=3, directions=15)
    assert est["mean"] == pytest.approx(.33)
    fit = fit_single_reference_water(np.tile(y, (6, 1)), b, v, sigma=0.)
    fit["physical"][0] = False
    assert region_result(fit, sides)["mean"] is None
    rows = [dict(a=est, b=est) for _ in range(8)]
    rows[3]["a"] = None
    report = arm_report(rows, ("a", "b"), [("a", "b")])
    assert not report["arms"]["a"]["agreement"]["passed"]
    assert report["arms"]["b"]["agreement"]["passed"]
    assert report["paired_error_change"]["a_minus_b"]["complete"] == 3
    with pytest.raises(ValueError):
        arm_report(rows[:-1], ("a", "b"), [])


def test_weighted_initialization_keeps_the_physical_gate():
    from pie.imaging.robust_water import fit_profile_water
    b, v, _ = example()
    fraction = np.array([.03, .33, .86])[:, None]
    signal = (1 - fraction) * np.exp(-.001 * b * (np.array([1.2, .7, .4]) @ (v*v)))
    signal += fraction * np.exp(-.003 * b)
    good = fit_profile_water(signal, b, v)
    assert good["physical"].all()
    assert np.allclose(good["f"], fraction[:, 0], atol=1.e-6)
    unphysical = .7 * np.exp(-.001 * b * (np.array([1.2, .7, -.1]) @ (v*v)))
    bad = fit_profile_water((unphysical + .3 * np.exp(-.003 * b))[None], b, v)
    assert not bad["physical"][0] and bad["reason"][0] == "tensor"
    with pytest.raises(ValueError):
        fit_profile_water(signal[:, 1:], b[1:], v[:, 1:])
