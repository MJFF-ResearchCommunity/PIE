"""Synthetic repeatability cases and prespecified boundary checks."""
import numpy as np
import pandas as pd
import pytest

from pie.imaging.icv_reliability import volume_stability


def test_icc_known_two_way_absolute_agreement():
    # Two-way absolute agreement on the classic six targets by four raters.
    d = pd.DataFrame([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6],
                      [10, 5, 6, 9], [6, 2, 4, 7]], columns=list("ABCD"))
    result = volume_stability(d)["estimate"]
    assert result["icc_a1"] == pytest.approx(.2898, abs=.0001)
    assert len(result["pairs"]) == 6


def test_percent_and_bias_are_separate_and_use_mm3():
    a = np.arange(10, 30) * 100_000.
    current = pd.DataFrame({"a": a, "b": a * 1.02})
    older = current.assign(b=a * 1.08)
    phase = pd.Series(["Z"] * 10 + ["A"] * 10)
    r = volume_stability(current, comparator=older.iloc[::-1], strata=phase)
    assert r == volume_stability(current.iloc[::-1], comparator=older, strata=phase.iloc[::-1])
    assert r["estimate"]["median_pct"] == pytest.approx(4/2.02)
    assert r["estimate"]["pairs"][0]["mean_ml"] == pytest.approx(39)
    assert r["paired_change_pp"]["lower"] == 20
    assert r["paired_change_pp"]["median"] == pytest.approx(4/2.02 - 16/2.08)
    assert r["estimate"]["within3"] == 20


def test_invalid_or_ambiguous_pairing_is_blocked():
    d = pd.DataFrame({"A": [1., 1., 1.], "B": [1., 1., 1.]})
    r = volume_stability(d)["estimate"]
    assert r["icc_a1"] is None and r["icc_ci95"] is None and r["icc_draws"] == 0
    for bad in (d.assign(A=0), d.assign(B=np.nan), d.rename(index={1: 0}), d.iloc[:1]):
        with pytest.raises(ValueError):
            volume_stability(bad)
    with pytest.raises(ValueError):
        volume_stability(d, comparator=d[["B", "A"]])
    with pytest.raises(ValueError):
        volume_stability(d, strata=pd.Series([1, 1, np.nan]))


def test_strata_kept_intact():
    a = np.arange(1, 21, dtype=float)
    d = pd.DataFrame({"x": a, "y": np.r_[a[:10], 2*a[10:]]})
    r = volume_stability(d, strata=pd.Series(np.repeat([0, 1], 10)))["estimate"]
    assert r["median_ci95"] == pytest.approx([100/3, 100/3])


def test_separate_decisions_and_lock(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from score_icv_repeats import decision, read_locked
    d = dict(n=9, median_pct=1., median_ci95=[.5, 2.], within3=9, pairs=[{"mean_pct": -1.}])
    assert decision("repeat", d) == "pass"
    assert decision("repeat", dict(d, within3=8)) == "fail"
    assert decision("repeat", dict(d, n=8)) == "inconclusive"
    t = dict(d, n=20, within5=18, max_pct=10., pairs=[{"mean_pct": -3.}] * 3)
    assert decision("travel", t) == "pass"
    assert decision("travel", dict(t, max_pct=10.01)) == "fail"
    path = tmp_path / "test.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="locked"):
        read_locked(path, "0"*64)
