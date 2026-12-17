"""Synthetic tests of scripts/check_platform_flair.py (platform check 3). Every table here is made up."""
import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("check_platform_flair", Path(__file__).resolve().parent.parent / "scripts" / "check_platform_flair.py")
cf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cf)


def _tables(n=240, seed=0):
    rng = np.random.default_rng(seed)
    vendors = rng.choice(["Siemens", "GE", "Philips", "Toshiba"], n, p=[0.35, 0.33, 0.27, 0.05])
    is3d = rng.random(n) < 0.6
    feats = pd.DataFrame({
        "patno": [str(9000 + i) for i in range(n)], "fs_image_id": [f"F{i:05d}" for i in range(n)], "manufacturer": vendors,
        "flair_3d": np.where(is3d, "True", "False"), "acquisition_date": "2020-01-01", "n_series": "1",
        "wmh_mm3": np.round(np.exp(rng.normal(5.8, 1.2, n)), 0).astype(str), "error": "",
        "voxel_mm": np.where(is3d, "1.0x1.0x1.0", "0.9x0.9x5.0"), "series_desc": "AX FLAIR", "shape": "256x256x40"})
    feats.loc[5, "error"] = "ValueError: no usable FLAIR volume"
    idx = []
    for i in range(n):
        p = 9000 + i
        idx.append({"zip": "/media/x/A.zip", "prefix": f"PPMI/{p}/AX_FLAIR/2020-01-01/S{i}/", "patno": p, "desc": "AX_FLAIR" if not is3d[i] else "3D_FLAIR",
                    "date": "2020-01-01", "image_id": f"S{i}", "n_files": 40 if not is3d[i] else 176, "selected": "True"})
        idx.append({"zip": "/media/x/B.zip", "prefix": f"PPMI/{p}/T2/2020-01-01/T{i}/", "patno": p, "desc": "AX_T2", "date": "2020-01-01",
                    "image_id": f"T{i}", "n_files": 40, "selected": "False"})
        idx.append({"zip": "/media/x/A.zip", "prefix": f"PPMI/{p}/AX_FLAIR/2022-01-01/U{i}/", "patno": p, "desc": "AX_FLAIR", "date": "2022-01-01",
                    "image_id": f"U{i}", "n_files": 40, "selected": "True"})
    return feats, pd.DataFrame(idx).astype(str)


def test_select_is_deterministic_eligible_and_fills_each_cell():
    feats, _ = _tables()
    a, b = cf.select(feats), cf.select(feats)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 6 * (cf.N_PER_CELL + cf.SPARES_PER_CELL)
    assert a.groupby("cell")["role"].apply(lambda r: (r == "drawn").sum()).eq(cf.N_PER_CELL).all()
    assert set(a["manufacturer"]) == set(cf.VENDORS)                    # no Toshiba
    assert (a["wmh_ref"] >= cf.MIN_WMH_MM3).all() and 9005 not in set(a["patno"])
    assert a["patno"].is_unique
    assert not cf.select(feats, seed=1)["patno"].tolist() == a["patno"].tolist()


def test_series_rows_are_the_selected_flair_rows_of_the_reference_date():
    feats, idx = _tables()
    sel = cf.select(feats)
    ser = cf.series_of(sel, idx)
    assert len(ser) == len(sel) and set(ser["date"]) == {"2020-01-01"} and set(ser["zip_name"]) == {"A.zip"}
    assert ser.set_index("patno")["flair_3d"].to_dict() == sel.set_index("patno")["flair_3d"].to_dict()
    m = cf.members(sel)
    assert len(m) == 4 * len(sel) and m[0].startswith(f"{cf.ARCHIVE_ROOT}/{sel['fs_image_id'].iloc[0]}/mri/")


def _inputs(tmp_path, sel, ser, missing_fs=(), missing_series=()):
    fs, zips = tmp_path / "fs", tmp_path / "zips"
    zips.mkdir()
    for s in sel.itertuples():
        if s.fs_image_id in missing_fs:
            continue
        for f in cf.FS_FILES:
            (fs / s.fs_image_id / f).parent.mkdir(parents=True, exist_ok=True)
            (fs / s.fs_image_id / f).write_bytes(b"x")
    with zipfile.ZipFile(zips / "A.zip", "w") as z:
        for r in ser.itertuples():
            if r.patno not in missing_series:
                z.writestr(r.prefix + "1.dcm", b"d")
    return zips, fs


def test_a_spare_replaces_a_drawn_scan_whose_inputs_are_missing(tmp_path):
    feats, idx = _tables()
    sel = cf.select(feats)
    sel = sel.assign(n_series=sel["n_series"].astype(int))
    ser = cf.series_of(sel, idx)
    first = sel[sel["role"] == "drawn"].iloc[0]
    second = sel[sel["role"] == "drawn"].iloc[3]
    zips, fs = _inputs(tmp_path, sel, ser, missing_fs={first["fs_image_id"]}, missing_series={int(second["patno"])})
    used = cf.choose(sel, lambda s: cf.inputs_complete(s, ser, zips, fs))
    assert len(used) == 12
    assert first["patno"] not in set(used["patno"]) and second["patno"] not in set(used["patno"])
    assert (used["role"] == "spare").sum() == 2


def test_process_one_points_the_rows_at_the_copies_and_keeps_failures(tmp_path):
    feats, idx = _tables()
    sel = cf.select(feats).assign(n_series=lambda d: d["n_series"].astype(int))
    ser = cf.series_of(sel, idx)
    seen = {}

    def fake(patno, rows, fs_dir, work, **kw):
        seen.update(patno=patno, rows=rows, fs_dir=fs_dir, kw=kw)
        return {"patno": patno, "wmh_mm3": 1.0}

    s = next(sel.itertuples())
    out = cf.process_one(s, ser, tmp_path / "z", tmp_path / "f", tmp_path / "w", fn=fake)
    assert out["error"] == "" and seen["rows"][0]["zip"] == str(tmp_path / "z" / "A.zip")
    assert seen["kw"] == {"keep_nifti": False, "method": "truenet", "prep": "fastsurfer"}

    def broken(*a, **k):
        raise RuntimeError("TrUE-Net failed")

    assert cf.process_one(s, ser, tmp_path, tmp_path, tmp_path, fn=broken)["error"].startswith("RuntimeError")


def _here(used, feats, change=None, err=None):
    ref = feats.set_index(feats["patno"].astype(int))
    rows = []
    for s in used.itertuples():
        r = ref.loc[s.patno]
        w = float(r["wmh_mm3"]) * (1 + (change or {}).get(s.patno, 0.0))
        rows.append({"patno": s.patno, "wmh_mm3": w, "error": (err or {}).get(s.patno, ""), "series_desc": r["series_desc"],
                     "shape": r["shape"], "voxel_mm": r["voxel_mm"], **{m: 1.0 for m in cf.REPORTED}})
    return pd.DataFrame(rows)


def _used():
    feats, _ = _tables()
    for m in cf.REPORTED:
        feats[m] = "1.0"
    sel = cf.select(feats)
    return feats, sel[sel["role"] == "drawn"]


def test_verdict_pass_fail_floor_error_and_incomplete():
    feats, used = _used()
    t, v = cf.compare(used, feats, {"a": _here(used, feats, {p: 0.01 for p in used["patno"]}), "b": _here(used, feats)})
    assert v["verdict"] == "pass" and t["within"].all()
    s = cf.summary(t, v)
    assert s["within_bar"] == 12 and s["run_b_vs_a"]["compared"] == 12 and "patno" not in str(s)
    p = int(used["patno"].iloc[0])
    assert cf.compare(used, feats, {"a": _here(used, feats, {p: 0.025})})[1]["verdict"] == "fail"
    assert cf.compare(used, feats, {"a": _here(used, feats, err={p: "RuntimeError: x"})})[1]["verdict"] == "fail"
    assert cf.compare(used.iloc[:-1], feats, {"a": _here(used, feats)})[1]["verdict"] == "incomplete"
    # the voxel floor: on a small volume, a change of 4 voxels passes and one of 6 fails
    small = feats.copy()
    small.loc[small["patno"].astype(int) == p, "wmh_mm3"] = "120.0"
    vox = cf.voxel_mm3(small.loc[small["patno"].astype(int) == p, "voxel_mm"].iloc[0])
    for k, want in ((4, "pass"), (6, "fail")):
        h = _here(used, small)
        h.loc[h["patno"] == p, "wmh_mm3"] = 120.0 + k * vox
        assert cf.compare(used, small, {"a": h})[1]["verdict"] == want


def test_bars_are_as_frozen():
    assert (cf.REL_BAR, cf.VOXEL_FLOOR, cf.MIN_WMH_MM3, cf.N_PER_CELL, cf.SEED) == (0.02, 5, 100.0, 2, 20261217)
    assert cf.voxel_mm3("0.9x0.9x5.0") == pytest.approx(4.05)


def test_compare_reads_its_tables_back_from_csv(tmp_path):
    """The run writes here_a.csv with an empty error cell, which reads back as NaN: that is not an error."""
    feats, used = _used()
    _here(used, feats, {p: 0.01 for p in used["patno"]}).to_csv(tmp_path / "here_a.csv", index=False)
    back = pd.read_csv(tmp_path / "here_a.csv", dtype=str)
    assert back["error"].isna().all()
    t, v = cf.compare(used, feats, {"a": back})
    assert v["verdict"] == "pass" and t["error_a"].eq("").all()
