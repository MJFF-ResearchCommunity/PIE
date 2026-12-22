"""Reference-noise scale, gain invariance and failure tests."""
import numpy as np
import pytest

from pie.imaging.noise_reference import (central_values, magnitude_reference, noise_comparison,
                                         quality_comparison, rayleigh_mad)
from validate_noise_reference import run


def test_rayleigh_reference_and_calibrated_mad():
    rng = np.random.default_rng(523)
    values = rng.rayleigh(1., size=(64, 60, 40, 8))
    median = np.median(values)
    assert rayleigh_mad() == pytest.approx(np.median(abs(values-median)), abs=.005)
    center, corner = magnitude_reference(values)
    assert center == pytest.approx(1., abs=.06)
    assert corner == pytest.approx(1., abs=.04)
    assert central_values(values).shape == (245, 8)
    values[:7] = values[-7:] = 0.
    middle, unavailable = magnitude_reference(values)
    assert middle == center and unavailable is None


def test_phantom_proxy_scaling_and_missing_frame():
    rng = np.random.default_rng(24)
    raw = rng.rayleigh(3., (36, 36, 30, 15))
    raw[10:26, 10:26, 10:20] = rng.normal(100., 3., (16, 16, 10, 15))
    noise = rng.rayleigh(3., (36, 36, 30, 6))
    b = np.repeat([.1, 500.], [5, 10])
    first = noise_comparison(raw, b, noise)
    scaled = noise_comparison(raw*8, b, noise*8)
    for k in ("background", "difference", "center", "corners"):
        assert first[k] == pytest.approx(3., abs=.4)
        assert scaled[k] == pytest.approx(first[k]*8)
    raw[..., -1] = 0.
    missing = noise_comparison(raw, b, noise)
    assert missing["missing"] == 1 and missing["background"] is None
    assert missing["difference"] == first["difference"]
    with pytest.raises(ValueError):
        noise_comparison(raw, b, noise[:-1])


def test_ranking_does_not_certify_calibration(tmp_path):
    rows = [dict(x=float(i), y=2.*i) for i in range(1, 10)]
    quality = quality_comparison(rows, "x", "y")
    assert quality["rho"] == 1 and not quality["passed"]
    assert quality_comparison(rows, "y", "y")["passed"]
    rows[0]["y"] = None
    assert not quality_comparison(rows, "y", "y")["passed"]
    (tmp_path / "noise.md").write_text("changed")
    with pytest.raises(ValueError, match="registration"):
        run(tmp_path, tmp_path/"absent.zip")
