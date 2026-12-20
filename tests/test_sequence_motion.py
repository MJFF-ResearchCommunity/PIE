"""Synthetic checks of sequence calibration, image handling and study blinding."""
from itertools import permutations
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from pie.imaging.motion_artifacts import artifact_features
from pie.imaging.motion_calibration import calibrate_review
from pie.imaging.sequence_motion import calibrate_sequence_ranks, stack_artifact_features


def test_separate_guarantees_and_conservative_ties():
    r = calibrate_sequence_ranks(np.arange(10.), range(10), protocol="t2", fitted_people=[90])
    assert r.rank == 10 and r.cutoff == 9 and r.marginal_bound == 1/11
    assert r.violation_bound == pytest.approx(.9**10)
    assert r.apply([9, 10], [20, 20], protocol="t2").tolist() == [False, True]
    np.testing.assert_allclose(r.p_values([-1, 9, 20], [21, 22, 23], protocol="t2"), [1, 2/11, 1/11])
    for i in (1, 90):
        with pytest.raises(ValueError, match="Reuse"):
            r.apply([3], [i], protocol="t2")
    with pytest.raises(ValueError, match="different"):
        r.apply([3], [32], protocol="t1")
    with pytest.raises(ValueError, match="finite"):
        r.apply([np.nan], [32], protocol="t2")
    with pytest.raises(ValueError, match="Too few"):
        calibrate_review(range(22), range(22), protocol="x")
    assert calibrate_review(range(29), range(29), protocol="x").rank == 29


@pytest.mark.parametrize("alpha,n", [(.1, 9), (.1, 19), (.05, 39), (.25, 12)])
def test_exact_exchangeable_false_positive_budget(alpha, n):
    flags = []
    for i in range(n+1):
        sample = np.delete(np.arange(n+1), i)
        ref = calibrate_sequence_ranks(sample, sample, protocol="test", alpha=alpha)
        flag = ref.apply([i], [i], protocol="test")[0]
        assert flag == (i > ref.cutoff)
        flags.append(flag)
    assert np.mean(flags) == ref.marginal_bound <= alpha


def test_reference_rejections():
    for roles in ([1]*9, [1, 2, 3, 4, 5, 6, 7, 8, ""], range(8)):
        with pytest.raises(ValueError):
            calibrate_sequence_ranks(range(len(roles)), roles, protocol="a")
    with pytest.raises(ValueError):
        calibrate_sequence_ranks(range(10), range(10), protocol="a", fitted_people=[9])
    with pytest.raises(ValueError):
        calibrate_sequence_ranks(range(10), range(10), protocol="a", alpha=0)
    r = calibrate_sequence_ranks(np.ones(10), range(10), protocol="a")
    assert r.p_values([1], [11], protocol="a").item() == 1


def stack():
    x, y = np.ogrid[-1:1:128j, -1:1:144j]
    brain = (.5 + np.sin(17*x)*.15) * ((x/.6)**2 + (y/.6)**2 < 1)
    a = np.random.default_rng(10).uniform(.005, .03, size=(128, 144, 13))
    return (a + brain[:, :, None]).astype("f4")


def test_stack_matches_individual_slices_on_each_axis(tmp_path):
    x = stack()
    paths = []
    for i in range(3, 10):
        paths.append(tmp_path / f"{i}.nii")
        nib.save(nib.Nifti1Image(x[:, :, i], np.eye(4)), paths[-1])
    expected, _ = artifact_features(paths)
    for axes in permutations(range(3)):
        m = np.diag([1., 1., 5., 1.])
        m[:3, :3] = m[:3, axes]
        actual, digest = stack_artifact_features(nib.Nifti1Image(x.transpose(axes), m))
        assert actual == pytest.approx(expected, abs=1.e-9) and len(digest) == 64


def test_no_silent_stack_substitution():
    x = stack()
    m = np.diag([1., 1., 6., 1.])
    for data, affine in ((x, np.eye(4)), (x[:, :, :6], m), (x[..., None], m),
                         (x * np.nan, m), (np.repeat(x[:, :, :1], 7, axis=2), m)):
        with pytest.raises(ValueError):
            stack_artifact_features(nib.Nifti1Image(data, affine))


def test_synthetic_decisions_blinding_and_missing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import validate_external_motion as study

    rows, predictions, grades, rules = {}, {}, {}, {}
    for seq, n in study.COUNTS.items():
        for person in range(n):
            part = "ranking" if n == 10 else "calibration" if person < 10 else "test"
            for motion in (0, 1):
                key = f"{person}-{seq}-{motion}"
                rows[key] = dict(sequence=seq, person=str(person), motion=motion, partition=part)
                predictions[key] = dict(score=float(motion), source=motion, local=None)
                grades[key] = 5-3*motion
    frame = study.blinded_frame(rows)
    changed = {k: dict(v, motion=1-v["motion"]) if v["partition"] == "test" else v for k, v in rows.items()}
    pd.testing.assert_frame_equal(frame, study.blinded_frame(changed))
    for seq in ("t1tirm", "t2tse", "mprage"):
        panel = frame[frame.sequence == seq]
        scores = pd.Series({key: predictions[key]["score"] for key in panel.index})
        rules[seq], flags = study.local_review(scores, panel, seq)
        assert len(flags) == 24 and sum(flags.values()) == 12
        for k, f in flags.items():
            predictions[k]["local"] = f
        incomplete = scores.drop(panel.index[panel.reference][0])
        assert "issue" in study.local_review(incomplete, panel, seq)[0]
    saved = dict(predictions=predictions, rules=rules)
    result = study.summarize(rows, saved, grades)
    assert result["primary_t2_pilot"]
    assert result["panels"]["flair"]["ranking"]["auc"] == 1
    assert result["panels"]["t2tse"]["quality"]["below_4"]["flagged"] == 12
    assert not study.summarize(changed, saved, grades)["primary_t2_pilot"]
    predictions["11-t2tse-0"] = dict(score=None, source=None, local=None)
    assert not study.summarize(rows, saved, grades)["primary_t2_pilot"]
    rows["1-t2tse-1"]["partition"] = "test"
    with pytest.raises(ValueError, match="Calibration patient"):
        study.blinded_frame(rows)
