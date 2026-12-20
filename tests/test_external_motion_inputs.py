"""Metadata and reference-table tests with invented records."""
from pathlib import Path

import pytest


def test_observer_alignment_and_duplicate_rejection(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import validate_external_motion as study

    fields = "participant_id\tsequence\tradiographer_1_score\tradiographer_2_score\tneuroradiologist_score\n"
    record = "sub-X\tA\t2\t3\t5\n"
    names = {f"ds004332/derivatives/observer_scores/acq-{s}_{kind}.tsv": (0, "")
             for s, kind in study.SEQUENCES.items()}
    monkeypatch.setattr(study, "source_files", lambda folder: names)
    monkeypatch.setattr(study, "download", lambda *args: (fields + record).encode())
    rows = {"a": dict(sequence="t2tse", path="sub-X_A.nii"),
            "b": dict(sequence="t2tse", path="sub-X_B.nii")}
    assert study.observer_grades(tmp_path, rows) == {"a": 3.75, "b": None}
    monkeypatch.setattr(study, "download", lambda *args: (fields + record*2).encode())
    with pytest.raises(ValueError, match="Duplicate"):
        study.observer_grades(tmp_path, rows)


def test_selection_rejects_reused_bytes_and_broken_pairs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from external_motion_inputs import COUNTS, SEQUENCES, select

    inventory = {}
    for seq, n in COUNTS.items():
        for i in range(n):
            for run in (1, 2):
                name = (f"ds004332/sub-S{i}/anat/sub-S{i}_acq-{seq}pmcoff_rec-wore_"
                        f"run-{run:02d}_{SEQUENCES[seq]}.nii")
                inventory[name] = (1200, f"{len(inventory):032x}")
    selected = select(inventory)
    assert len(selected) == 152
    groups = {s: {v["person"] for v in selected.values() if v["sequence"] == s
                  and v["partition"] == "calibration"} for s in ("t2tse", "t1tirm", "mprage")}
    assert groups["t2tse"] == groups["t1tirm"] == groups["mprage"]
    assert len(groups["t2tse"]) == 10
    a, b = list(inventory)[:2]
    with pytest.raises(ValueError):
        select({**inventory, a: inventory[b]})
    inventory.pop(a)
    with pytest.raises(ValueError):
        select(inventory)
