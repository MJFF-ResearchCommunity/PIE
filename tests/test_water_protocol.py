"""Independent checks of acquisition eligibility, visit identity and held-out prediction."""
from pathlib import Path

import numpy as np
import pytest

from pie.imaging.water_protocol import (
    axis_support, protocol_support, reference_comparison, reference_report, shell_inventory,
)


def acquisition(low=32, high=32, zeros=7, middle=0):
    b = np.repeat([500., 1000., 1500.], [low, middle, high])
    b = np.insert(b, np.linspace(0, len(b), zeros, dtype=int), 0.)
    v = np.random.default_rng(447).normal(size=(3, len(b)))
    v /= np.linalg.norm(v, axis=0)
    v[:, b == 0] = 0.
    return b, v


@pytest.mark.parametrize("bad", [[], [[500]], [0, -1], [np.nan], [np.inf]])
def test_invalid_weights(bad):
    with pytest.raises(ValueError):
        shell_inventory(bad)


def test_true_zeros_and_inclusive_nominal_tolerance():
    assert shell_inventory([0, 4, 449, 450, 550, 551, 1449, 1450, 1550, 1551]) == dict(
        n=10, zeros=1, low=2, high=2, count_candidate=False)
    for zeros in (1, 2, 6):
        b, v = acquisition(zeros=zeros)
        info = protocol_support(b, v)
        assert info["sampling_ok"] == (zeros >= 2)
        assert info["preferred_references"] == (zeros >= 6)
    order = np.argsort(b)
    assert not protocol_support(b[order], v[:, order])["preferred_references"]
    with pytest.raises(ValueError, match="true"):
        protocol_support(b[b != 0], v[:, b != 0])
    assert not protocol_support(*acquisition(low=15, high=60))["sampling_ok"]


def test_antipodal_chain_and_coplanar_directions_reject_nominal_passes():
    angles = np.deg2rad([0., .4, .8, 180., 90.])
    v = np.array([np.cos(angles), np.sin(angles), np.zeros(len(angles))])
    assert axis_support(v) == axis_support(v[:, ::-1]) == 2
    with pytest.raises(ValueError):
        axis_support(2*v)
    b, v = acquisition()
    lo = np.flatnonzero(b == 500)
    v[:, lo[0]] = -v[:, lo[1]]
    support = protocol_support(b, v)
    assert support["count_candidate"] and support["low_axes"] == 31 and not support["sampling_ok"]
    t = np.arange(32)*np.pi/32
    v[:, lo] = np.array([np.cos(t), np.sin(t), np.zeros(32)])
    support = protocol_support(b, v)
    assert support["low_axes"] == 32 and not support["low_rank_ok"] and not support["sampling_ok"]


def signal():
    b, v = acquisition(low=15, high=60, middle=15)
    tensor = np.diag([.0008, .0009, .0007])
    d = (v * (tensor @ v)).sum(0)
    y = 1000 * (.75 * np.exp(-b*d) + .25 * np.exp(-b*.003))
    return np.tile(y, (8, 1)), b, v, np.repeat([1, 2], 4)


def test_withheld_signal_cannot_change_fit_or_calibration():
    y, b, v, sides = signal()
    refs = np.full((1200, 7), 1000.)
    schedule = np.insert(b, [1, 2, 7, 10, 14, 19], 250.)
    first = reference_comparison(y, b, v, sides, brain_references=refs, full_schedule=schedule)
    y[:, b == 1000] += 100.
    second = reference_comparison(y, b, v, sides, brain_references=refs, full_schedule=schedule)
    assert first["arms"] == second["arms"] and first["calibration"] == second["calibration"]
    for arm in first["arms"].values():
        assert arm["mean"] == pytest.approx(.25, abs=.0001)
    for method, outcome in second["predictions"].items():
        assert first["predictions"][method]["rmse"] < .0001
        assert outcome["common"] == 8 and outcome["count"] == 15
        assert outcome["rmse"] == pytest.approx(.10, abs=.0001)
    with pytest.raises(ValueError, match="schedule"):
        reference_comparison(y, b, v, sides, brain_references=refs, full_schedule=schedule[1:])
    with pytest.raises(ValueError, match="intermediate"):
        keep = b != 1000
        reference_comparison(y[:, keep], b[keep], v[:, keep], sides, brain_references=refs)


def test_inadequate_calibration_and_failed_placement_stay_in_denominator():
    row = reference_comparison(*signal(), brain_references=np.ones((999, 7)))
    assert row["arms"]["calibrated"] is row["predictions"]["calibrated"] is None
    failure = dict(arms=dict.fromkeys(row["arms"]), predictions={})
    result = reference_report([row, row, failure, row])
    assert result["placement_failures"] == 1
    assert result["predictions"]["repeated"]["rmse_percent"]["complete"] == 1
    assert result["predictions"]["calibrated"]["rmse_percent"]["complete"] == 0
    assert result["arms"]["repeated"]["agreement"]["planned"] == 2
    assert not result["arms"]["repeated"]["agreement"]["passed"]


def test_select_sessions_by_number_reject_alias_conflicts_and_repeat_images(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from collect_water_baselines import baseline_pairs

    rows, files = [], {}
    for i in [10, 3, 2]:
        session = f"sub-P1_ses-{i}"
        rows.append(dict(PatientName="P1", SessionID=f"P1_Baseline{i}", SessionNumber=session))
        for run in (1, 2):
            stem = f"ds006072/sub-P1/ses-{i}/dwi/{session}_acq-ABCDdMRIb1500_run-{run}_dwi"
            for ext in [".nii", ".bval", ".bvec"]:
                files[stem+ext] = (10, str(i)+ext)
    rows.append(dict(PatientName="P1R", SessionID="P1R_Baseline1", SessionNumber="sub-P1R_ses-1"))
    a, b = baseline_pairs(rows, files)
    assert len(a) == len(b) == 2 and "ses-2/" in a[0] and "ses-3/" in b[0]
    with pytest.raises(ValueError, match="aliases"):
        baseline_pairs(rows, {**files, b[0]: files[a[0]]})
    with pytest.raises(ValueError, match="Duplicate"):
        baseline_pairs(rows, {**files, **{key: files[a[0]] for key in b}})


def test_audit_checks_side_thresholds_counts_and_reported_acceptance():
    from pie.imaging.water_protocol import coverage_audit

    def visit(left, right, accepted):
        counts = dict(physical=left+right, tensor=20-left-right)
        record = dict(total=[10, 10], valid=[left, right], counts=counts, mean=.2 if accepted else None)
        return {"arms": {"one": record, "repeated": record, "calibrated": None}}

    ok = visit(8, 8, True)
    output = coverage_audit([ok, visit(7, 10, False), visit(9, 7, False), visit(6, 7, False)])
    assert output["one"] == dict(planned=4, fitted=4, left_only=1, right_only=1, both=1,
                                 median_worse_side=.7)
    assert output["calibrated"]["median_worse_side"] is None
    with pytest.raises(ValueError, match="acceptance"):
        coverage_audit([ok, visit(8, 7, True)])
    with pytest.raises(ValueError, match="counts"):
        coverage_audit([ok, visit(11, 8, True)])


def test_screen_summary_exports_only_counts_and_table_identity(monkeypatch, tmp_path):
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from screen_water_inputs import summarize

    table = dict(shell_inventory(acquisition()[0]), digest="a"*64, key="sub-private/file.bval")
    absent = dict(samples=[], errors=[])
    root = dict(samples=[table], errors=[])
    records = dict(catalog={"ds222": dict(tag="1.0.1")}, screen={"ds222": absent},
                   expanded={"ds222": dict(main=absent, inherited=root)}, catalog_errors=[])
    for key, value in records.items():
        (tmp_path / (key + ".json")).write_text(json.dumps(value))
    summarize(tmp_path)
    assert "sub-private" not in (tmp_path / "screen_table.json").read_text()
    report = json.loads((tmp_path / "screen_report.json").read_text())
    assert report["candidate_tables"] == report["root_matches"] == 1
    assert report["first_pass_tables"] == 0
