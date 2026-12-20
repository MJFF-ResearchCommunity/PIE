from pathlib import Path

import numpy as np
import pytest

from pie.imaging.motion_challenge import challenge_summary


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import validate_adult_motion
    return validate_adult_motion


def test_frozen_challenge_uses_matched_doses(study):
    trajectory = study.trajectory
    steps = trajectory("subject", 512)
    np.testing.assert_array_equal(steps, trajectory("subject", 512))
    assert not np.array_equal(steps, trajectory("other", 512))
    assert np.linalg.norm(steps, axis=1).max() == pytest.approx(1.)
    assert np.count_nonzero(np.diff(steps, axis=0).any(axis=1)) == 6


def test_full_reference_and_strict_ties(study):
    threshold, rule_info = study.threshold, study.rule_info
    rows = {str(i): dict(values=dict(original=dict(local=i))) for i in range(60)}
    rule = threshold(rows, "local")
    assert rule.rank == 59 and rule.cutoff == 58 and rule.violation_bound < .05
    assert "_excluded" not in rule_info(rule)
    assert list(rule.apply([58, 59], ["a", "b"], protocol=rule.protocol)) == [False, True]
    with pytest.raises(ValueError):
        rule.apply([59], ["5"], protocol=rule.protocol)
    rows["4"]["values"]["original"] = {"issue": "invalid"}
    assert threshold(rows, "local") is None
    rows.pop("4")
    with pytest.raises(ValueError):
        threshold(rows, "local")


def test_challenge_has_no_clinical_labels_and_missing_fails(study):
    evaluate = study.evaluate
    rows = {str(i): dict(values=dict(original=dict(local=0, local_flag=0),
                                      large=dict(local=1, local_flag=1))) for i in range(90)}
    out = evaluate(rows, "local", "large")
    assert out["challenge_pass"] and out["perturbation_flagged"]["success"] == 90
    assert out["unchanged_retained"]["success"] == 90
    assert not {"sensitivity", "specificity", "cutoff_pass"}.intersection(out)
    rows["0"]["values"]["large"] = {"issue": "unreadable"}
    result = evaluate(rows, "local", "large")
    assert not result["challenge_pass"] and result["complete_pairs"] == 89
    assert result["missing_scans"] == 1
    rows.pop("0")
    with pytest.raises(ValueError):
        evaluate(rows, "local", "large")


def test_cannot_count_two_unchanged_images_as_one_pair():
    row = dict(person="x", perturbed=0, score=0, flag=0)
    with pytest.raises(ValueError):
        challenge_summary([row, row], expected=1, seed=3)
