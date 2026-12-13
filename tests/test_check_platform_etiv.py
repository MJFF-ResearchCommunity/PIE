"""eTIV platform check and fill (scripts/check_platform_etiv.py) on synthetic tables and transforms; no scan is read
and FreeSurfer is not called."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "check_platform_etiv", Path(__file__).resolve().parent.parent / "scripts" / "check_platform_etiv.py")
pe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pe)


def _tables(n=9, rel=0.0, seed=0):
    """A reference table and a run table for the same ``n`` scans, the run off by the relative amount ``rel``."""
    rng = np.random.default_rng(seed)
    ref = pd.DataFrame({"IMAGEID": [f"X{i:03d}" for i in range(n)], "eTIV": rng.uniform(1.2e6, 1.8e6, n)})
    run = pd.DataFrame({"IMAGEID": ref["IMAGEID"], "eTIV": ref["eTIV"] * (1 + rel), "afd": "pass", "seconds": 30.0, "error": ""})
    return ref, run


def test_identical_values_pass():
    ref, run = _tables()
    res, pairs = pe.compare(run, ref)
    assert res["pass"] and res["n_compared"] == 9 and res["n_identical"] == 9 and res["rel_diff_max"] == 0
    assert res["n_over_tol"] == 0 and len(pairs) == 9


def test_a_difference_inside_the_tolerance_passes_and_one_outside_fails():
    ref, run = _tables(rel=0.0005)
    assert pe.compare(run, ref)[0]["pass"]
    run.loc[3, "eTIV"] = ref.loc[3, "eTIV"] * 1.002          # one scan 0.2 % off
    res, _ = pe.compare(run, ref)
    assert not res["pass"] and res["n_over_tol"] == 1 and res["rel_diff_max"] == pytest.approx(0.002)
    run.loc[3, "eTIV"] = ref.loc[3, "eTIV"] * 0.998          # the sign does not matter
    assert not pe.compare(run, ref)[0]["pass"]


def test_a_scan_without_an_etiv_here_fails_the_check():
    ref, run = _tables()
    run.loc[2, ["eTIV", "afd"]] = [np.nan, "fail"]            # rejected by talairach_afd on this machine
    res, _ = pe.compare(run, ref)
    assert not res["pass"] and res["n_without_etiv_here"] == 1
    ref, run = _tables()
    run.loc[5, ["eTIV", "error"]] = [np.nan, "RuntimeError: talairach_avi exited 1"]
    res, _ = pe.compare(run, ref)
    assert not res["pass"] and res["n_errors"] == 1


def test_scans_without_a_reference_value_are_not_compared_and_none_compared_is_a_fail():
    ref, run = _tables()
    ref.loc[[0, 1], "eTIV"] = np.nan
    res, pairs = pe.compare(run, ref)
    assert res["pass"] and res["n_compared"] == 7 and res["n_without_reference"] == 2 and len(pairs) == 7
    ref["eTIV"] = np.nan
    res, _ = pe.compare(run, ref)
    assert not res["pass"] and res["n_compared"] == 0 and res["rel_diff_max"] is None


def _xfm(path, m):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [" ".join(f"{v:.6f}" for v in r) for r in np.asarray(m).reshape(3, 4)]
    path.write_text("MNI Transform File\n% avi2talxfm\n\nTransform_Type = Linear;\nLinear_Transform =\n" + "\n".join(rows) + ";\n")


def test_transform_comparison_counts_identical_files_and_reports_the_largest_element_difference(tmp_path):
    from pie.imaging.fastsurfer import ETIV_SCALE, etiv_from_xfm

    m = np.array([[1.1, 0.01, 0, 2], [0, 1.2, 0.02, -3], [0.03, 0, 1.05, 4]])
    for sid, d in (("A", 0.0), ("B", 0.004)):
        _xfm(tmp_path / "here" / sid / "mri" / "transforms" / "talairach.xfm", m + d * np.eye(3, 4))
        _xfm(tmp_path / "ref" / sid / "mri" / "transforms" / "talairach.xfm", m)
    _xfm(tmp_path / "here" / "C" / "mri" / "transforms" / "talairach.xfm", m)          # no reference file for C
    res = pe.compare_xfm(["A", "B", "C"], tmp_path / "here", tmp_path / "ref")
    assert res == {"n_with_reference_xfm": 2, "n_identical_xfm": 1, "max_abs_element_diff": pytest.approx(0.004)}
    assert pe.compare_xfm(["C"], tmp_path / "here", tmp_path / "ref")["max_abs_element_diff"] is None
    x = tmp_path / "ref" / "A" / "mri" / "transforms" / "talairach.xfm"
    assert pe.xfm_values(x) == pytest.approx(m.ravel())
    assert etiv_from_xfm(x) == pytest.approx(ETIV_SCALE / np.linalg.det(m[:, :3]))


def _idps_text():
    """A fastsurfer_idps.csv as text cells: three rows with an eTIV, three without."""
    return pd.DataFrame({"PATNO": ["1", "1", "2", "3", "4", "5"], "IMAGEID": ["X1", "X2", "X3", "X4", "X5", "X6"],
                         "eTIV": ["1500000.123456789", "", "1612345.5", "", "", "1400000.0"],
                         "vol_Left_Putamen": ["4321.0999999999995", "4000.5", "", "3900.25", "4100.0", "4050.75"]})


def test_fill_writes_only_empty_cells_and_changes_nothing_else():
    table = _idps_text()
    run = pd.DataFrame({"IMAGEID": ["X2", "X4", "X5", "X6", "X9"], "eTIV": [1.45e6, np.nan, 1523456.789012345, 9.9e6, 1.3e6]})
    new, info = pe.fill(table, run)
    assert info == {"rows": 6, "rows_filled": 2, "rows_already_set_left_alone": 1, "run_values_without_a_row": 1,
                    "rows_with_etiv_before": 3, "rows_with_etiv_after": 5}
    assert list(new["eTIV"]) == ["1500000.123456789", "1450000.0", "1612345.5", "", "1523456.789012345", "1400000.0"]
    assert float(new.loc[4, "eTIV"]) == 1523456.789012345                      # written with full precision
    assert new.drop(columns="eTIV").equals(table.drop(columns="eTIV"))
    assert table.loc[1, "eTIV"] == ""                                          # the input table is not modified


def test_fill_round_trips_through_csv_without_touching_other_rows(tmp_path):
    table = _idps_text()
    src, out, run_csv = tmp_path / "fastsurfer_idps.csv", tmp_path / "filled.csv", tmp_path / "etiv_run.csv"
    table.to_csv(src, index=False)
    pd.DataFrame({"IMAGEID": ["X4"], "eTIV": [1.7e6], "afd": ["pass"], "seconds": [31.0], "error": [""]}).to_csv(run_csv, index=False)
    info = pe.main(["fill", "--run", str(run_csv), "--table", str(src), "--out", str(out)])
    assert info["rows_filled"] == 1
    before, after = src.read_text().splitlines(), out.read_text().splitlines()
    assert len(before) == len(after) and [i for i, (a, b) in enumerate(zip(before, after)) if a != b] == [4]
    assert after[4] == "3,X4,1700000.0,3900.25"


class _Serial:
    """Stands in for the process pool: same interface, runs in this process."""

    def __init__(self, workers):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    map = staticmethod(map)


def test_run_writes_one_row_per_scan_keeps_finished_scans_and_retries_errors(tmp_path, monkeypatch):
    calls = []

    def fake(args, fail=()):
        sid = args[1]
        calls.append(sid)
        bad = sid in fail
        return {"IMAGEID": sid, "eTIV": np.nan if bad else 1.5e6, "afd": "" if bad else "pass",
                "error": "RuntimeError: x" if bad else "", "seconds": 1.0}

    monkeypatch.setattr(pe, "ProcessPoolExecutor", _Serial)
    monkeypatch.setattr(pe, "_one", lambda a: fake(a, fail=("S2",)))
    out = tmp_path / "etiv_run.csv"
    t = pe.run(tmp_path, ["S1", "S2", "S3"], out)
    assert list(t["IMAGEID"]) == ["S1", "S2", "S3"] and t["eTIV"].notna().sum() == 2 and calls == ["S1", "S2", "S3"]
    assert list(pd.read_csv(out).columns) == pe.COLUMNS
    calls.clear()
    monkeypatch.setattr(pe, "_one", fake)                                      # second call: only the failed scan runs
    t = pe.run(tmp_path, ["S1", "S2", "S3"], out)
    assert calls == ["S2"] and sorted(t["IMAGEID"]) == ["S1", "S2", "S3"] and t["eTIV"].notna().all()
    assert len(pd.read_csv(out)) == 3


def test_a_scan_folder_missing_an_input_is_an_error_row_not_a_crash(tmp_path):
    (tmp_path / "S1" / "mri").mkdir(parents=True)
    row = pe._one((str(tmp_path), "S1"))
    assert np.isnan(row["eTIV"]) and row["error"].startswith("FileNotFoundError: missing mri/orig.mgz")
