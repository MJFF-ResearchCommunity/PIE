"""External BIDS test (scripts/analyse_bids_public.py) on fully synthetic data: no real value, label or identifier."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
spec = importlib.util.spec_from_file_location("analyse_bids_public", SCRIPTS / "analyse_bids_public.py")
bp = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bp
spec.loader.exec_module(bp)


def test_the_gate_set_is_fifteen_structures_with_pie_column_names():
    assert len(bp.STRUCTURES) == 15 and len(set(bp.STRUCTURES) & set(bp.EXTRA)) == 0
    assert bp.col("Left-Lateral-Ventricle") == "vol_Left_Lateral_Ventricle" and bp.col("Brain-Stem") == "vol_Brain_Stem"
    assert bp.col("Left-Accumbens-area") == "vol_Left_Accumbens_area" and bp.col("3rd-Ventricle") == "vol_3rd_Ventricle"


def test_wanted_keeps_t1w_images_sidecars_and_root_tables_only():
    keys = [("ds1/participants.tsv", 10, "a"), ("ds1/README", 5, "b"), ("ds1/sub-A/anat/sub-A_T1w.nii.gz", 99, "c"),
            ("ds1/sub-A/anat/sub-A_T1w.json", 9, "d"), ("ds1/sub-A/ses-1/anat/sub-A_ses-1_T1w.nii.gz", 98, "e"),
            ("ds1/sub-A/func/sub-A_task-rest_bold.nii.gz", 999, "f"), ("ds1/derivatives/x/sub-A/anat/sub-A_T1w.nii.gz", 97, "g"),
            ("ds1/sub-A/anat/sub-A_T2w.nii.gz", 96, "h"), ("ds1/task-rest_bold.json", 3, "i")]
    assert [k for k, _, _ in bp.wanted(keys, "ds1")] == [k for k, _, _ in keys[:5]]


def test_checked_refuses_a_wrong_size_or_md5():
    blob = b"synthetic bytes"
    assert bp.checked(blob, len(blob), hashlib.md5(blob).hexdigest()) == hashlib.sha256(blob).hexdigest()
    assert bp.checked(blob, len(blob)) == hashlib.sha256(blob).hexdigest()
    with pytest.raises(ValueError):
        bp.checked(blob, len(blob) + 1)
    with pytest.raises(ValueError):
        bp.checked(blob, len(blob), "0" * 32)


def test_gate1_needs_95_percent_complete_in_every_dataset():
    frames, _ = bp.synthetic(lost=(2, 2))                     # 43 of 45 and 53 of 55: both at the bar
    g = bp.gate1(frames)
    assert g["ds000245"]["complete"] == 43 and g["ds005892"]["complete"] == 53 and g["pass"]
    frames, _ = bp.synthetic(lost=(3, 0))                     # 42 of 45 fails, whatever the other dataset does
    g = bp.gate1(frames)
    assert not g["ds000245"]["pass"] and g["ds005892"]["pass"] and not g["pass"]


def test_gate2_passes_on_close_agreement_and_reports_offsets():
    frames, ref = bp.synthetic(noise=0.15)
    g = bp.gate2(frames["ds000245"], ref, boot=200)
    assert g["n"] == 44 and g["pass"] and g["pass_ccc"] and g["pass_min_r"] and g["pass_etiv"]
    assert g["median_ccc_ci"][0] <= g["median_ccc"] <= g["median_ccc_ci"][1] and g["min_r_structure"] in bp.STRUCTURES
    assert set(g["structures"]) == set(bp.STRUCTURES) and set(g["extra"]) == set(bp.EXTRA)
    assert all(1.5 < v["bias_pct"] < 4.5 for v in g["structures"].values())                # the fake reference reads 3 % low
    assert abs(g["etiv"]["mean_diff_pct"] + 1) < 0.5 and g["without_robust_z_outliers"]["n"] == 44


def test_gate2_fails_on_noise_and_on_one_bad_structure():
    frames, ref = bp.synthetic(noise=1.6)
    g = bp.gate2(frames["ds000245"], ref, boot=50)
    assert not g["pass_ccc"] and not g["pass"]
    frames, ref = bp.synthetic(noise=0.15)
    rng = np.random.default_rng(0)
    ref["ref_Left-Amygdala"] = rng.normal(1500, 200, len(ref))                             # one structure unrelated to PIE's
    g = bp.gate2(frames["ds000245"], ref, boot=50)
    assert g["pass_ccc"] and not g["pass_min_r"] and g["min_r_structure"] == "Left-Amygdala" and not g["pass"]
    frames, ref = bp.synthetic(noise=0.15)
    ref["ref_eTIV"] *= 1.08                                                                # eTIV 7 % apart
    g = bp.gate2(frames["ds000245"], ref, boot=50)
    assert g["pass_ccc"] and g["pass_min_r"] and not g["pass_etiv"] and not g["pass"]


def test_gate2_uses_only_qc_passing_rows_with_a_reference():
    frames, ref = bp.synthetic(noise=0.15, lost=(0, 0))
    d = frames["ds000245"]
    d.loc[d.index[:5], "qc_pass"] = False
    g = bp.gate2(d, ref.iloc[2:], boot=50)                    # rows 0-4 fail QC; rows 0-1 also lack a reference
    assert g["n"] == 40 and g["qc_pass_without_reference"] == 0
    g = bp.gate2(d, ref.iloc[10:], boot=50)
    assert g["n"] == 35 and g["qc_pass_without_reference"] == 5
    assert not bp.gate2(d.iloc[:12], ref, boot=50)["pass"]    # 7 pairs: too few


def test_partial_r_removes_a_covariate_and_drops_constant_columns():
    rng = np.random.default_rng(2)
    z = rng.normal(size=400)
    x, y = z + rng.normal(size=400), z + rng.normal(size=400)                              # related only through z
    assert bp.partial_r(y, x, np.zeros((400, 1)))["r"] > 0.3
    p = bp.partial_r(y, x, np.column_stack([z, np.ones(400)]))
    assert abs(p["r"]) < 0.12 and p["covariates"] == 1 and p["ci"][0] < p["r"] < p["ci"][1] and p["p"] > 0.01


def test_gate3_needs_all_three_age_effects_in_the_expected_direction():
    frames, _ = bp.synthetic()
    g = bp.gate3(pd.concat(list(frames.values()), ignore_index=True))
    assert g["n"] == 98 and g["pass"] and set(g["structures"]) == set(bp.AGE_SET)
    assert g["structures"]["Hippocampus"]["r"] < 0 < g["structures"]["Lateral-Ventricle"]["r"]
    assert set(g["by_dataset"]) == set(bp.DATASETS) and "Thalamus" in g["controls_only"]
    frames, _ = bp.synthetic(age_effect=0.0)
    assert not bp.gate3(pd.concat(list(frames.values()), ignore_index=True))["pass"]
    frames, _ = bp.synthetic()
    pooled = pd.concat(list(frames.values()), ignore_index=True)
    lv = [bp.col("Left-Lateral-Ventricle"), bp.col("Right-Lateral-Ventricle")]
    pooled[lv] = pooled[lv].mean().to_numpy() * 2 - pooled[lv]                             # ventricles shrinking with age
    g = bp.gate3(pooled)
    assert g["structures"]["Lateral-Ventricle"]["r"] < 0 and not g["structures"]["Lateral-Ventricle"]["pass"] and not g["pass"]


def test_group_differences_and_normative_context_are_reported():
    frames, ref = bp.synthetic()
    pooled = pd.concat(list(frames.values()), ignore_index=True)
    d = bp.group_differences(pooled)
    assert set(d) == set(bp.DATASETS) and all(abs(d[ds]["Putamen"]) < 1.5 for ds in d)
    rng = np.random.default_rng(5)
    n = 240                                                   # a fake "PPMI" table: controls in three fake batches
    ppmi = pd.DataFrame(1000 * (6 + rng.normal(size=(n, 15))), columns=[bp.col(s) for s in bp.STRUCTURES])
    ppmi = ppmi.assign(dx="HC", batch=rng.choice(["A", "B", "C"], n), age=rng.normal(62, 9, n), sex=rng.integers(0, 2, n).astype(float),
                       eTIV=rng.normal(1.5e6, 1.3e5, n))
    ctx = bp.normative_context(pooled, ppmi)
    assert ctx["ppmi_controls"] == n and ctx["ppmi_batches"] == 3 and set(ctx["datasets"]) == set(bp.DATASETS)
    assert ctx["datasets"]["ds005892"]["mean_z_abs_max"] >= ctx["datasets"]["ds005892"]["mean_z_abs_median"] >= 0
    res = bp.analyse(frames, ref, ppmi=ppmi, boot=50)
    assert "normative_against_ppmi_controls" in res["reported"] and isinstance(res["validated"], bool)


def _fake_run(tmp_path, ds, subs, rows):
    """A fake BIDS folder and the work folder PIE would leave for it (every value synthetic)."""
    from pie.imaging.cohorts import subject_key

    root, work = tmp_path / "data" / ds, tmp_path / "work" / ds
    work.mkdir(parents=True)
    for s in subs:
        (root / f"sub-{s}" / "anat").mkdir(parents=True)
        (root / f"sub-{s}" / "anat" / f"sub-{s}_T1w.nii.gz").write_bytes(b"fake")
    pd.DataFrame({"image_id": [f"B{i:010d}" for i in range(len(subs))], "participant_id": subs,
                  "patno": [subject_key(f"BIDS:{ds}", s) for s in subs]}).to_csv(work / "sessions.csv", index=False)
    rng = np.random.default_rng(7)
    names = [bp.col(s) for s in bp.STRUCTURES + bp.EXTRA]
    idps = pd.DataFrame(1000 * (6 + rng.normal(size=(rows, len(names)))), columns=names)
    idps = idps.assign(IMAGEID=[f"B{i:010d}" for i in range(rows)], BrainSegVol=1.1e6, eTIV=1.5e6, Manufacturer="Siemens", MagneticFieldStrength=3.0)
    idps.to_csv(work / "fastsurfer_idps.csv", index=False)
    return root, work


def test_load_dataset_counts_the_flow_and_joins_participants(tmp_path):
    subs = [f"CTL{i:02d}" for i in range(4)] + [f"ODN{i:02d}" for i in range(3)]
    root, work = _fake_run(tmp_path, "ds000245", subs, rows=6)                             # the seventh scan produced nothing
    pd.DataFrame({"participant_id": [f"sub-{s}" for s in subs] + ["sub-ODP99"], "Age": [60 + i for i in range(8)], "Gender": list("MFMFMFMF")}
                 ).to_csv(root / "participants.tsv", sep="\t", index=False)
    (work / "failures.csv").write_text('1,B0000000006,"synthetic failure"\n')
    idps = pd.read_csv(work / "fastsurfer_idps.csv")
    idps.loc[0, "vol_Left_Putamen"] = 0.0                     # an empty label fails PIE's T1 QC
    idps.loc[1, "eTIV"] = np.nan                              # a rejected talairach registration
    idps.to_csv(work / "fastsurfer_idps.csv", index=False)
    d, flow = bp.load_dataset("ds000245", tmp_path / "data", tmp_path / "work")
    assert flow["participants_tsv"] == 8 and flow["with_t1w"] == 7 and flow["indexed"] == 7 and flow["segmented"] == 6
    assert flow["keys_as_expected"] and flow["qc_pass"] == 5 and flow["with_etiv"] == 5 and flow["complete"] == 4 and flow["failure_lines"] == 1
    assert flow["groups"] == {"control": 4, "PD": 3} and len(d) == 7 and d["dataset"].eq("ds000245").all()
    assert d.loc[d["sub"].eq("sub-CTL01"), "sex"].iloc[0] == 0.0 and d.loc[d["sub"].eq("sub-ODN00"), "age"].iloc[0] == 64
    assert not d.loc[d["sub"].eq("sub-ODN02"), "complete"].iloc[0]


def test_load_dataset_survives_a_run_that_produced_nothing(tmp_path):
    root, work = _fake_run(tmp_path, "ds005892", ["MJF901", "MJF902"], rows=0)
    (work / "fastsurfer_idps.csv").write_text("\n")
    pd.DataFrame({"participant_id": ["sub-MJF901", "sub-MJF902"], "group": ["Control", "PD-MCI"], "age": [61, 72], "sex": ["F", "M"]}
                 ).to_csv(root / "participants.tsv", sep="\t", index=False)
    d, flow = bp.load_dataset("ds005892", tmp_path / "data", tmp_path / "work")
    assert flow["segmented"] == 0 and flow["complete"] == 0 and len(d) == 2 and not d["complete"].any()
    assert list(d["group"]) == ["control", "PD"]


def test_reference_reads_freesurfer_6_names_and_the_version(tmp_path):
    p = tmp_path / "reference" / "ds000245" / "sub-CTL00" / "stats"
    p.mkdir(parents=True)
    rows = ["# cvs_version $Id: mri_segstats.c,v 0.0 synthetic $",
            "# Measure EstimatedTotalIntraCranialVol, eTIV, Estimated Total Intracranial Volume, 1500000.000000, mm^3"]
    names = ["Left-Thalamus-Proper", "Right-Thalamus-Proper"] + [s for s in bp.STRUCTURES + bp.EXTRA if "Thalamus" not in s]
    rows += [f"  {i} {i} 100 {1000 + i}.0 {n} 1 1 1 1 1" for i, n in enumerate(names)]
    (p / "aseg.stats").write_text("\n".join(rows) + "\n")
    ref, versions = bp.reference(tmp_path)
    assert len(ref) == 1 and ref["sub"].iloc[0] == "sub-CTL00" and ref["ref_eTIV"].iloc[0] == 1.5e6
    assert ref["ref_Left-Thalamus"].iloc[0] == 1000.0 and ref["ref_Right-Thalamus"].iloc[0] == 1001.0
    assert not ref.isna().any().any() and versions == ["$Id: mri_segstats.c,v 0.0 synthetic $"]


def test_end_to_end_synthetic_and_the_run_once_guard(tmp_path, capsys):
    res = bp.main(["analyse", "--synthetic", "--out", str(tmp_path)])
    saved = json.loads((tmp_path / "synthetic_result.json").read_text())
    assert saved["synthetic"] and saved["validated"] == res["validated"] and res["validated"]
    assert "VALIDATED" in capsys.readouterr().out
    (tmp_path / "bids_public_result.json").write_text("{}")
    with pytest.raises(SystemExit):
        bp.main(["analyse", "--data", str(tmp_path), "--work", str(tmp_path), "--out", str(tmp_path)])
