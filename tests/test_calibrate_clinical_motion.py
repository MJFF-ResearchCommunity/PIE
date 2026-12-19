"""Synthetic full clinical pipeline, including the lock and hidden-role boundary."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pie.imaging.motion_calibration import SLICE_FEATURES


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def test_blinding_and_prospective_lock(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import calibrate_clinical_motion as m

    d, x, names = {}, {}, []
    random = np.random.default_rng(19)
    for i in range(204):
        split = "fit" if i < 80 else "calibration" if i < 140 else "test"
        for role in (0, 1):
            k = f"image-{i}-{role}"
            d[k] = dict(group=k, role=role, person=str(i), split=split, filename=k+".nii.gz")
            x[k] = dict(zip(SLICE_FEATURES, random.normal(size=len(SLICE_FEATURES)) + role*2))
            names.append((k, 1+2*role))
    def fake_source(folder, seq):
        n = 120 if seq == "T1ce" else 18
        t = pd.DataFrame(dict(sub=np.repeat(np.arange(n).astype(str), 2),
                              motion=np.tile([0, 1], n), audit_score=np.tile([0., 10.], n),
                              audit_flag=np.tile([0, 1], n),
                              filename=[f"image-{j//2}-{j%2}.nii.gz" for j in range(n*2)]))
        t.index = t.index.astype(str)
        ref = t.iloc[::2].iloc[:60]
        return ref, t.iloc[120:] if seq == "T1ce" else t
    monkeypatch.setattr(m, "data_3d", fake_source)
    features = tmp_path / "measurements.json"
    features.write_text(json.dumps(x))
    for dim in ("2D", "3D"):
        pd.DataFrame(names, columns=["name", "level"]).to_csv(tmp_path / f"ratings-{dim}.tsv",
                                                            sep="\t", index=False)
    m.freeze_fit(None, tmp_path, d, digest(features))
    fitted = digest(tmp_path / "fit.json")
    assert m.masks(d).loc[lambda a: a.split == "test", "motion"].isna().all()
    altered = {k: dict(row, role=1-row["role"]) if row["split"] == "test" else row
               for k, row in d.items()}
    m.predict(None, tmp_path, altered, fitted)
    preds = digest(tmp_path / "predictions.json")
    # Flipping all test roles cannot change the scores or flags.
    m.predict(None, tmp_path, d, fitted)
    assert digest(tmp_path / "predictions.json") == preds
    tables = {dim: digest(tmp_path / f"ratings-{dim}.tsv") for dim in ("2D", "3D")}
    report = m.score(None, tmp_path, d, preds, fitted, tables)
    assert report["2D"]["complete_pairs"] == 64
    assert report["2D"]["motion"]["levels"]["3"]["n"] == 64
    assert report["T1ce"]["rule"]["rank"] == 59
    assert report["T1w"]["rule"]["cutoff"] is None
    assert "ci95" not in report["T1w"]["sensitivity"]
    with pytest.raises(ValueError, match="frozen"):
        m.score(None, tmp_path, d, "0" * 64, fitted, tables)
    features.write_text("{}")
    with pytest.raises(ValueError, match="frozen"):
        m.predict(None, tmp_path, d, fitted)


def test_reader_table_ambiguity(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import calibrate_clinical_motion as m
    raw = b'"name"\t"level"\n"one"\t1\n"one"\t2\n"two"\t0\n"three"\t3\n'
    assert m.clinical_ratings(raw) == {"three": 3}
