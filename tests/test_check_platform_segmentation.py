"""Platform check (scripts/check_platform_segmentation.py) on synthetic tables and label maps; no scan is read."""
import importlib.util
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "check_platform_segmentation", Path(__file__).resolve().parent.parent / "scripts" / "check_platform_segmentation.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def _idps(n=300, seed=0):
    rng = np.random.default_rng(seed)
    makers = rng.choice(["SIEMENS", "Siemens Healthineers", "GE MEDICAL SYSTEMS", "Philips", "Philips Medical Systems", "Other Co"],
                        size=n)
    return pd.DataFrame({"PATNO": rng.integers(1, 120, n), "IMAGEID": [f"X{i:04d}" for i in rng.permutation(n)],
                         "Manufacturer": makers})


def test_vendor_names():
    assert [pc.vendor(v) for v in ("SIEMENS", "Philips Medical Systems", "GE MEDICAL SYSTEMS", "ge", None, "Agent")] == \
        ["siemens", "philips", "ge", "ge", "other", "other"]


def test_select_is_deterministic_meets_the_quota_and_stays_outside_the_frozen_sample():
    idps = _idps()
    frozen = list(range(1, 40))
    available = set(idps["IMAGEID"]) - {"X0003", "X0007"}
    a = pc.select(idps, frozen, available)
    b = pc.select(idps.sample(frac=1, random_state=5), frozen, available)      # row order does not matter
    assert a.equals(b) and len(a) == pc.N_SCANS
    assert a["vendor"].value_counts().to_dict() == {"siemens": 4, "ge": 3, "philips": 3}
    assert not a["PATNO"].isin(frozen).any() and a["PATNO"].is_unique and set(a["IMAGEID"]) <= available
    assert not pc.select(idps, frozen, available, seed=1).equals(a)


def test_select_tops_up_when_a_manufacturer_has_too_few():
    idps = _idps()
    idps = idps[~idps["Manufacturer"].str.startswith("GE")]
    a = pc.select(idps, [], set(idps["IMAGEID"]))
    assert len(a) == pc.N_SCANS and "ge" not in set(a["vendor"])


def test_dice_by_label():
    a = np.zeros((6, 6, 6), np.int16)
    b = a.copy()
    a[:2], b[:2] = 4, 4                       # identical: 72 voxels each
    a[2:4, :3], b[2:4, :2] = 12, 12           # 36 against 24, 24 shared
    b[5, 5, 5] = 2035                         # only in b
    d = pc.dice_by_label(a, b)
    assert d[4] == 1.0 and np.isclose(d[12], 2 * 24 / 60) and d[2035] == 0.0 and 0 not in d


def _subject(folder: Path, seg: np.ndarray, voxel_mm3=1.0, shift=0.0):
    (folder / "mri").mkdir(parents=True)
    (folder / "stats").mkdir()
    nib.save(nib.MGHImage(seg.astype(np.int32), np.eye(4)), folder / pc.SEG)
    nib.save(nib.MGHImage((seg > 0).astype(np.uint8) * 100, np.eye(4)), folder / "mri" / "orig.mgz")
    lines = ["# Measure BrainSeg, BrainSegVol, Brain Segmentation Volume, 1.0, mm^3",
             "# ColHeaders Index SegId NVoxels Volume_mm3 StructName"]
    for i, label in enumerate(sorted(set(np.unique(seg)) - {0}), 1):
        n = int((seg == label).sum())
        lines.append(f"{i} {label} {n} {n * voxel_mm3 + shift:.1f} {pc.GATE.get(int(label), f'Label-{label}')}")
    (folder / pc.STATS).write_text("\n".join(lines) + "\n")


def _brain(rng):
    seg = np.zeros((40, 40, 40), np.int32)
    for k, label in enumerate(list(pc.GATE) + [2, 41]):
        x = (k % 5) * 8
        y = (k // 5) * 10
        seg[x:x + 7, y:y + 9, 5:35] = label          # 1,890 voxels each
    return seg


def test_compare_and_verdict(tmp_path):
    rng = np.random.default_rng(1)
    seg = _brain(rng)
    picked = pd.DataFrame({"PATNO": [1, 2], "IMAGEID": ["S1", "S2"], "vendor": ["siemens", "ge"]})
    picked.to_csv(tmp_path / "selection.csv", index=False)
    for sid in picked["IMAGEID"]:
        _subject(tmp_path / "ref" / sid, seg)
        _subject(tmp_path / "work" / "fastsurfer" / sid, seg)
    args = ["compare", "--selection", str(tmp_path / "selection.csv"), "--reference", str(tmp_path / "ref"),
            "--work", str(tmp_path / "work"), "--out", str(tmp_path / "cmp.csv")]
    result = pc.main(args)
    assert result["passed"] and result["gate_min_dice"] == 1.0 and result["gate_max_rel_volume_diff"] == 0.0
    assert result["identical_label_maps"] == 2 and result["orig.mgz_identical_scans"] == 2
    table = pd.read_csv(tmp_path / "cmp.csv")
    assert len(table) == 2 * (len(pc.GATE) + 2) and table["gate"].sum() == 2 * len(pc.GATE)

    # a few boundary voxels of one gate structure move in one scan: still inside both bars
    near = seg.copy()
    near[0, 0, 5:9] = 0                                     # 4 of 1,890 voxels of label 4
    import shutil
    shutil.rmtree(tmp_path / "work" / "fastsurfer" / "S2")
    _subject(tmp_path / "work" / "fastsurfer" / "S2", near)
    result = pc.main(args)
    assert result["passed"] and 0.998 < result["gate_min_dice"] < 1 and result["identical_label_maps"] == 1

    # a larger change fails on both bars; a change in an ungated label alone does not
    far = seg.copy()
    far[0:1, 0:9, 5:35] = 0                                 # 270 voxels of label 4
    shutil.rmtree(tmp_path / "work" / "fastsurfer" / "S2")
    _subject(tmp_path / "work" / "fastsurfer" / "S2", far)
    result = pc.main(args)
    assert not result["passed"] and result["gate_min_dice"] < pc.DICE_BAR
    assert result["gate_by_structure"]["Left-Lateral-Ventricle"]["max_rel_diff"] > pc.VOLUME_BAR
    other = seg.copy()
    other[seg == 2] = 0
    other[0:3, 30:39, 5:35] = 2
    shutil.rmtree(tmp_path / "work" / "fastsurfer" / "S2")
    _subject(tmp_path / "work" / "fastsurfer" / "S2", other)
    result = pc.main(args)
    assert result["passed"] and result["other_min_dice"] < 0.9

    # a scan that was not processed here fails the check
    shutil.rmtree(tmp_path / "work" / "fastsurfer" / "S1")
    result = pc.main(args)
    assert not result["passed"] and result["scans_compared"] == 1 and not result["complete"]


def test_a_different_grid_is_not_compared(tmp_path):
    seg = _brain(np.random.default_rng(2))
    _subject(tmp_path / "a", seg)
    _subject(tmp_path / "b", seg[:, :, :39])
    rows, summary = pc.compare_scan(tmp_path / "a", tmp_path / "b")
    assert rows == [] and summary["same_grid"] is False
