"""G1 runner for documentation/preregistration_flair_wmh.md ("Procedure"): PIE's pinned FastSurfer and TrUE-Net
(FastSurfer preparation, probability >= 0.5) on the 110 MICCAI WMH 2017 test subjects, scored on the label grid with
``analyse_flair_wmh.mask_metrics``. Written after the freeze and before any challenge file was downloaded.

  fetch  the 450 files G1 needs from DataverseNL doi:10.34894/AECRSD into --data, checksums verified: per test subject
         orig/FLAIR, orig/3DT1 and wmh; per training subject wmh and observer O3's annotation. Downloading means
         accepting the dataset's Terms of Use (CC BY-NC 4.0)
  check  mask_metrics against the challenge's evaluation.py (hjkuijf/wmhchallenge @ cd4f691, sha256 pinned below) on
         observer O3 against the reference, 60 training subjects (not test data): every metric must agree to 1e-6.
         evaluation.py is given the reference as float32 (see check)
  run    every test subject, one row each in --metrics; a subject that fails is kept with its error

  PYTHONPATH=. venv_imaging/bin/python scripts/run_flair_wmh_g1.py fetch --data D
  PYTHONPATH=. venv_imaging/bin/python scripts/run_flair_wmh_g1.py check --data D --evaluation evaluation.py
  PYTHONPATH=. venv_imaging/bin/python scripts/run_flair_wmh_g1.py run --data D --work W --metrics W/wmh_g1_metrics.csv
  PYTHONPATH=. venv_imaging/bin/python scripts/analyse_flair_wmh.py g1 --metrics W/wmh_g1_metrics.csv --out W
"""
import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("analyse_flair_wmh", Path(__file__).resolve().parent / "analyse_flair_wmh.py")
wmh_analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wmh_analysis)

DOI, API = "doi:10.34894/AECRSD", "https://dataverse.nl/api"
EVALUATION_SHA256 = "d3366e911d0ec015ae2bef5da5b0b57858dd6b3ae08611eaedab85a63559e31b"
SITES = dict(zip(["Utrecht", "Singapore", "Amsterdam/GE3T", "Amsterdam/GE1T5", "Amsterdam/Philips_VU .PETMR_01."],
                 wmh_analysis.SCANNERS))                    # dataset folder -> the pre-registration's scanner name
N_TEST = {"Utrecht": 30, "Singapore": 30, "Amsterdam/GE3T": 30, "Amsterdam/GE1T5": 10, "Amsterdam/Philips_VU .PETMR_01.": 10}
TEST_FILES = ("orig/FLAIR.nii.gz", "orig/3DT1.nii.gz", "wmh.nii.gz")
O3 = Path("additional_annotations/observer_o3/training")
COLS = ["subject", "scanner", "dice", "lesion_recall", "lesion_f1", "avd_pct", "vol_ref_mm3", "vol_pred_mm3", "error"]


def _digest(path, kind):
    h = hashlib.new(kind.replace("-", "").lower())
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _get(url, timeout=300):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "pie-client"}), timeout=timeout)


def needed(listing):
    """(folder, name, dataFile) of the files G1 uses, from the dataset's file listing."""
    for f in listing:
        d, name = f.get("directoryLabel", ""), f["label"]
        if ((d.startswith("test/") and ((d.endswith("/orig") and name in ("FLAIR.nii.gz", "3DT1.nii.gz")) or name == "wmh.nii.gz"))
                or (d.startswith("training/") and name == "wmh.nii.gz") or (d.startswith(f"{O3}/") and name == "result.nii.gz")):
            yield d, name, f["dataFile"]


def fetch(data):
    with _get(f"{API}/datasets/:persistentId/versions/:latest/files?persistentId={DOI}", 120) as r:
        files = list(needed(json.load(r)["data"]))
    if len(files) != 450:
        raise SystemExit(f"the listing gives {len(files)} needed files, not 450: the dataset changed")
    print(f"{len(files)} files from {DOI}; downloading accepts its Terms of Use (CC BY-NC 4.0)", flush=True)
    for k, (d, name, df) in enumerate(files, 1):
        dst, ck = data / d / name, df["checksum"]
        if dst.exists() and _digest(dst, ck["type"]) == ck["value"]:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{name}.part")
        with _get(f"{API}/access/datafile/{df['id']}") as r, open(tmp, "wb") as o:
            shutil.copyfileobj(r, o)
        if _digest(tmp, ck["type"]) != ck["value"]:
            raise SystemExit(f"checksum mismatch: {d}/{name}")
        tmp.replace(dst)
        if k % 50 == 0:
            print(f"{k}/{len(files)}", flush=True)
    print("fetch done", flush=True)


def test_subjects(data):
    """(subject, scanner, folder) for the 110 test subjects. Refuses an incomplete download: a missing file must not be
    scored as a subject that failed to process."""
    out = []
    for site, n in N_TEST.items():
        root = data / "test" / site
        dirs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: int(p.name)) if root.is_dir() else []
        missing = [p / f for p in dirs for f in TEST_FILES if not (p / f).exists()]
        if len(dirs) != n or missing:
            raise SystemExit(f"test/{site}: {len(dirs)} of {n} subjects, {len(missing)} files missing; run fetch first")
        out += [(f"{site}/{p.name}", SITES[site], p) for p in dirs]
    return out


def to_label_grid(img, ref):
    """``img``'s array on ``ref``'s grid when the two grids differ only by axis permutations and flips (what
    fslreorient2std does): exact nearest-neighbour resampling. Raises otherwise."""
    from nibabel.orientations import apply_orientation, inv_ornt_aff, io_orientation, ornt_transform

    t = ornt_transform(io_orientation(img.affine), io_orientation(ref.affine))
    arr = apply_orientation(np.asanyarray(img.dataobj), t)
    if arr.shape != ref.shape or not np.allclose(img.affine @ inv_ornt_aff(t, img.shape), ref.affine, atol=1e-3):
        raise RuntimeError("the grid is not an axis permutation of the label grid")
    return arr


def score(folder, truenet_dir, prob):
    """Procedure steps 3-4: the label grid shared by orig/FLAIR and wmh.nii.gz (asserted), the reoriented FLAIR carried
    back onto it (asserted equal to orig/FLAIR, so the mapping is exact), then the binary prediction and mask_metrics.
    Returns (metrics, prediction on the label grid)."""
    from pie.imaging.flair import WMH_PROB

    flair, ref = nib.load(folder / "orig" / "FLAIR.nii.gz"), nib.load(folder / "wmh.nii.gz")
    if flair.shape != ref.shape or not np.allclose(flair.affine, ref.affine, atol=1e-3):
        raise RuntimeError("orig/FLAIR and wmh.nii.gz are not on one grid")
    prep = nib.load(truenet_dir / "FLAIR.nii.gz")                 # fslreorient2std's output, the grid TrUE-Net predicts on
    if prob.shape != prep.shape or not np.allclose(prob.affine, prep.affine, atol=1e-3):
        raise RuntimeError("TrUE-Net's map is not on the prepared FLAIR grid")
    a, b = to_label_grid(prep, ref).astype(float), np.asanyarray(flair.dataobj).astype(float)
    if not np.allclose(a, b, rtol=1e-4, atol=1e-4 * max(np.abs(b).max(), 1.0)):
        raise RuntimeError("the prepared FLAIR does not map voxel for voxel onto orig/FLAIR")
    pred = to_label_grid(nib.Nifti1Image((np.asanyarray(prob.dataobj) >= WMH_PROB).astype(np.uint8), prob.affine), ref) > 0
    vox = float(np.prod(ref.header.get_zooms()[:3]))
    return wmh_analysis.mask_metrics(np.asanyarray(ref.dataobj), pred, vox), pred


def run_one(job):
    from pie.imaging import fastsurfer, flair

    subject, scanner, folder, work, threads = job
    sid = re.sub(r"[^A-Za-z0-9_]", "", subject.replace("/", "_"))  # no spaces or dots: FreeSurfer and TrUE-Net paths
    row = {"subject": subject, "scanner": scanner}
    try:
        fs, tn, t1 = work / "fastsurfer", work / "truenet" / sid, work / "t1" / f"{sid}_T1w.nii.gz"
        if not t1.exists():
            t1.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(folder / "orig" / "3DT1.nii.gz", t1)
        fastsurfer.segment(t1, fs, sid, threads=threads)             # single-scan path, as PIE's T1 stream
        if not fastsurfer.complete_segmentation(fs, sid):
            raise RuntimeError("FastSurfer left no segmentation")
        fastsurfer.finish_stats(fs, sid, threads=threads)            # N4 -> orig_nu, which the preparation reads
        prob = flair.run_truenet(folder / "orig" / "FLAIR.nii.gz", nib.load(fs / sid / "mri" / "orig.mgz"), tn,
                                 prep="fastsurfer", fastsurfer_dir=fs / sid)
        m, pred = score(folder, tn, prob)
        (work / "pred").mkdir(exist_ok=True)
        ref = nib.load(folder / "wmh.nii.gz")
        nib.save(nib.Nifti1Image(pred.astype(np.uint8), ref.affine), work / "pred" / f"{sid}.nii.gz")
        shutil.rmtree(tn, ignore_errors=True)
        row.update(m, error="")
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return row


def _write(rows, metrics):
    order = {s: i for i, s in enumerate(sorted({r["subject"] for r in rows}))}
    tmp = metrics.with_name(f".{metrics.name}.partial")
    pd.DataFrame(sorted(rows, key=lambda r: order[r["subject"]]), columns=COLS).to_csv(tmp, index=False)
    tmp.replace(metrics)


def run(data, work, metrics, workers, threads, retry_errors):
    subjects = test_subjects(data)
    work.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(metrics).fillna({"error": ""}).to_dict("records") if metrics.exists() else []
    if retry_errors:
        rows = [r for r in rows if not r["error"]]
    done = {r["subject"] for r in rows}
    todo = [s for s in subjects if s[0] not in done]
    print(f"{len(todo)} test subjects to run ({len(done)} done)", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        futures = [ex.submit(run_one, (*s, work, threads)) for s in todo]
        for k, f in enumerate(as_completed(futures), 1):
            rows.append(f.result())
            _write(rows, metrics)
            print(f"{k}/{len(todo)} {'ok' if not rows[-1]['error'] else 'ERROR ' + rows[-1]['error']}", flush=True)


def check(data, evaluation):
    """mask_metrics against evaluation.py on identical inputs; returns True when every metric agrees to 1e-6."""
    if _digest(evaluation, "sha256") != EVALUATION_SHA256:
        raise SystemExit(f"{evaluation} is not evaluation.py at cd4f691 (sha256 {EVALUATION_SHA256})")
    spec = importlib.util.spec_from_file_location("wmh_evaluation", evaluation)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    annotations = sorted((data / O3).rglob("result.nii.gz"))
    if len(annotations) != 60:
        raise SystemExit(f"{len(annotations)} of 60 observer-O3 annotations; run fetch first")
    import SimpleITK as sitk
    import tempfile

    diffs, tmp = [], Path(tempfile.mkdtemp())
    for a in annotations:
        ref = data / "training" / a.parent.relative_to(data / O3) / "wmh.nii.gz"
        # SimpleITK casts evaluation.py's thresholds (0.5, 1.5, 2.5) to the pixel type: on an integer-typed reference
        # [0.5, 1.5] becomes [0, 1] and all background counts as WMH. It gets a float32 copy (same values), the type
        # its thresholds were written for; mask_metrics reads the file as stored.
        fref = tmp / "wmh.nii.gz"
        sitk.WriteImage(sitk.Cast(sitk.ReadImage(str(ref)), sitk.sitkFloat32), str(fref))
        t, r = ev.getImages(str(fref), str(a))
        recall, f1 = ev.getLesionDetection(t, r)
        e = {"dice": ev.getDSC(t, r), "avd_pct": ev.getAVD(t, r), "lesion_recall": recall, "lesion_f1": f1}
        o3 = np.asanyarray(nib.load(a).dataobj)
        pred = o3 >= (1 if np.issubdtype(o3.dtype, np.integer) else 0.5)   # evaluation.py's binarisation of a result
        m = wmh_analysis.mask_metrics(np.asanyarray(nib.load(ref).dataobj), pred)
        diffs.append({k: abs(m[k] - v) for k, v in e.items()})
    shutil.rmtree(tmp, ignore_errors=True)
    worst = pd.DataFrame(diffs).max()
    ok = bool((worst <= 1e-6).all())
    print(f"check: {len(diffs)} training subjects, O3 vs reference; max |mask_metrics - evaluation.py|: "
          + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()) + f" -> {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["fetch", "check", "run"])
    ap.add_argument("--data", type=Path, required=True, help="folder holding the dataset's test/, training/, additional_annotations/")
    ap.add_argument("--evaluation", type=Path, help="check: the challenge's evaluation.py at cd4f691")
    ap.add_argument("--work", type=Path, help="run: FastSurfer, TrUE-Net and prediction folders")
    ap.add_argument("--metrics", type=Path, help="run: the per-subject table analyse_flair_wmh.py g1 reads")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--retry-errors", action="store_true", help="run: re-attempt subjects whose row has an error")
    a = ap.parse_args()
    if a.step == "fetch":
        fetch(a.data.resolve())
    elif a.step == "check":
        raise SystemExit(0 if check(a.data.resolve(), a.evaluation) else 1)
    else:
        run(a.data.resolve(), a.work.resolve(), a.metrics.resolve(), a.workers, a.threads, a.retry_errors)
