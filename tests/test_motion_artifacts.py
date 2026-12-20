"""All inputs are synthetic. Exercise guards as well as numerical behaviour."""
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from pie.imaging.motion_artifacts import (
    ARTIFACT_FEATURES, artifact_features, artifact_slice_features, fit_artifact_review,
)
from pie.imaging.motion_calibration import SLICE_FEATURES


def phantom(seed=0):
    a, b = np.ogrid[-1:1:128j, -1:1:152j]
    head = ((a/.68)**2 + (b/.61)**2 < 1).astype(float)
    image = .02 + head * (.7 + np.cos(21*a)*.15 + np.sin(27*b)*.15)
    return (image + np.random.default_rng(seed).uniform(0, .02, image.shape)).astype("f4")


def test_physical_features_and_permutation(tmp_path):
    paths = []
    for i in range(3):
        paths.append(tmp_path / f"{i}.nii.gz")
        nib.save(nib.Nifti1Image(phantom(i), np.eye(4)), paths[-1])
    a, ids = artifact_features(paths)
    b, reverse = artifact_features(reversed(paths))
    assert len(ids) == 3 and ids == reverse[::-1]
    assert a == b and set(a) == set(ARTIFACT_FEATURES) and len(a) == 52
    assert all(np.isfinite(list(a.values())))
    with pytest.raises(ValueError, match="Repeated"):
        artifact_features(paths + [paths[0]])
    with pytest.raises(ValueError, match="Empty"):
        artifact_features([])


def test_axis_and_intensity_invariance():
    x = phantom()
    def values(y):
        data, _ = artifact_slice_features(nib.Nifti1Image(y, np.eye(4)))
        return np.array([data[k] for k in sorted(data)])
    np.testing.assert_allclose(values(x), values(x.T[::-1] * 2), atol=1.e-9)
    ghost = x + .1*np.roll(x, 32, axis=0)
    assert not np.allclose(values(x), values(ghost))


def test_fail_closed_on_invalid_geometry_and_no_air():
    for x in (np.ones((96, 96), dtype="f4"), phantom() + 10,
              np.stack([phantom()] * 2, axis=2), phantom() * np.nan):
        with pytest.raises(ValueError):
            artifact_slice_features(nib.Nifti1Image(x, np.eye(4)))


def test_model_rejects_incomplete_pairs_and_leakage():
    x = pd.DataFrame(np.random.default_rng(44).normal(size=(40, len(ARTIFACT_FEATURES))),
                     columns=ARTIFACT_FEATURES)
    people = np.repeat(np.arange(20), 2)
    y = np.tile([0, 1], 20)
    with pytest.raises(ValueError, match="opposite"):
        fit_artifact_review(x, people, y*0, protocol="v2")
    with pytest.raises(ValueError, match="features"):
        fit_artifact_review(x.assign(role=y), people, y, protocol="v2")
    model = fit_artifact_review(x, people, y, protocol="v2")
    with pytest.raises(ValueError, match="reused"):
        model.score(x, people, protocol="v2")
    with pytest.raises(ValueError, match="Protocol"):
        model.score(x, range(40, 80), protocol="different")
    rule = model.calibrate(x, range(40, 80))
    with pytest.raises(ValueError, match="calibration"):
        rule.apply([.1], [40], protocol="v2")


def test_hidden_roles_and_paired_difference(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import validate_motion_artifacts as study

    monkeypatch.setattr(study, "PANELS", {"T1ce": (20, 46, 21)})
    rows, features = {}, {}
    for i in range(87):
        for r in (0, 1):
            k = f"{i}-{r}"
            rows[k] = dict(person=str(i), role=r, group=k, filename=k, seq="T1ce",
                           split="fit" if i < 20 else "calibration" if i < 66 else "test")
            features[k] = dict(candidate=dict.fromkeys(ARTIFACT_FEATURES, float(r)),
                               comparator=dict.fromkeys(SLICE_FEATURES, float(r)))
    data = study.partition(rows)
    assert data.loc[data.split == "test", "role"].isna().all()
    altered = {k: dict(v, role=1-v["role"]) if v["split"] == "test" else v for k, v in rows.items()}
    pd.testing.assert_frame_equal(study.partition(altered), data)
    locks, predictions = study.predict(data, features)
    assert locks["T1ce"]["candidate"]["threshold"]["rank"] == 45
    result = study.score(rows, predictions, {})
    assert result["panels"]["T1ce"]["candidate"]["cutoff_pass"]
    assert result["panels"]["T1ce"]["auc_difference"]["ci95"] == [0., 0.]
    assert not result["primary_improvement"]
    assert not study.score(altered, predictions, {})["panels"]["T1ce"]["candidate"]["ordering_pass"]
    with pytest.raises(ValueError, match="prediction"):
        study.score(rows, {}, {})
    with pytest.raises(ValueError, match="visible"):
        study.predict(data.fillna(1), features)
    rows["86-1"]["person"] = "0"
    with pytest.raises(ValueError, match="partition"):
        study.partition(rows)


def test_auc_delta_ties(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from validate_motion_artifacts import paired_auc_difference

    frame = pd.DataFrame({"sub": [1, 1, 2, 2], "motion": [0, 1]*2,
                          "candidate": [0, 1, 0, 1], "comparator": [.5]*4})
    assert paired_auc_difference(frame) == {"estimate": .5, "ci95": [.5, .5]}
