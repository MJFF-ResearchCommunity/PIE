"""Evaluate separately registered coverage and reference-noise consistency."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from coordinate_inputs import CONTROLS, LOCKS, _sources
from pie.imaging.coordinate_evidence import observed_summary
from pie.imaging.coordinate_observations import Acquisition, evaluate_pair, local_series
from pie.imaging.coordinate_transfer import GradientFrames
from pie.imaging.extended_sampling import extend_acquisition
from pie.imaging.noise_reference import quality_comparison, split_noise_reference
from prepare_paired_dwi import signature
from recover_coordinate_motion import RIGID, read_locked, verify_plan
from validate_noise_reference import ARCHIVE, PLAN as NOISE, series

PLAN = "e4f9c4c59483f7cb5f65267033933b6ed5aab3bb81e0356cd031b458b04e2393"
PRIMARY = dict(later="e675295916b78ddcc3859c26adc28875306ac8a786064799a0603efe7d190f46",
               scanner="c1dacc6bb5da7c15dba953ea02c41c492c55002a0a83c7d62c584d402f1ac4d9")


def corrected_series(paths, panel, i):
    _, later, _, transfer, previous = paths
    if panel == "later":
        folder = later / "rigid" / str(i)
        saved = read_locked(folder / "record.json", read_locked(later / "later_rigid.json", RIGID)[i])
        file, expected = folder / "processed.nii", saved["image"]
    else:
        control = read_locked(transfer / "alignment" / str(i) / "control.json",
                              read_locked(transfer / "controls.json", CONTROLS)[i])
        base, index = (previous, i) if i < 22 else (transfer, i-22)
        folder = base / "corrected" / str(index)
        info = read_locked(folder / "movement.json", control["correction"])
        file, expected = folder / "aligned.nii", info["digest"]
    if signature(file) != expected:
        raise ValueError("Corrected image differs")
    return nib.load(file)


def expanded(paths, panel, index, path, sample, visit):
    b = sample["b"]
    name = str(path.with_name(path.name.split(".nii")[0]))
    raw_b, raw_v = np.loadtxt(name+".bval"), np.loadtxt(name+".bvec")
    high = raw_b == raw_b.max()
    raw = raw_v[:, high]
    r = sample["to_source"][:3, :3]
    axes = GradientFrames.from_native(raw, sample["v"][:, b == b.max()], sample["grid"], r)
    blocks = tuple(local_series(sample, side) for side in (0, 1))
    native = Acquisition(axes, raw, r, blocks, b, visit["background"], visit["motion"])
    if native.diagnostics() != visit:
        raise ValueError("Original local measures differ")
    image = corrected_series(paths, panel, index)
    retain = raw_b[raw_b != 250] != 1000 if panel == "later" else np.ones(len(raw_b), bool)
    return extend_acquisition(native, sample, image, retain)


def extended_panel(out, paths, panel):
    initial = read_locked(out / (panel+"_records.json"), PRIMARY[panel])
    inventory = read_locked(paths[0] / (panel+"_inputs.json"), LOCKS[panel])
    rows = []
    prior = None
    for i, (info, (path, _, _)) in enumerate(zip(inventory, _sources(out, paths, panel), strict=True)):
        record = initial[i//2]
        file = paths[0] / panel / f"{i}.npz"
        if signature(file) != info["digest"]:
            raise ValueError("Registered neighborhood changed")
        with np.load(file, allow_pickle=False) as sample:
            scan = expanded(paths, panel, i, path, sample, record["visits"][i % 2])
        if i % 2:
            row = evaluate_pair(prior, scan, radius_mm=10., include_diagnostics=False)
            if any(row[k] != record[k] for k in ("pose", "scanner", "image")):
                raise ValueError("Original pose or schedule changed")
            row["visits"] = record["visits"]
            rows.append(row)
            print(panel, "expanded pair", len(rows), flush=True)
        else:
            prior = scan
    result = observed_summary(rows, panel)
    result["adequate"] = result["primary"]["n"] >= .9*len(initial)
    seal(out / (panel+"_wide_records.json"), rows)
    return result


def run(out, phantom, inputs):
    verify_plan(out)
    if signature(out / "coverage.md") != PLAN or signature(out / "noise.md") != NOISE:
        raise ValueError("Supplementary plans differ")
    if signature(phantom) != ARCHIVE:
        raise ValueError("Noise archive differs")
    rows = []
    with ZipFile(phantom) as archive:
        for mb in ("MBNO", "MB2", "MB3"):
            for sense in (1, 2, 3):
                image, _ = series(archive, mb, sense, noise=True)
                result = split_noise_reference(image.get_fdata(dtype=np.float32))
                rows.append(dict(multiband=mb, sense=sense, **result))
    seal(out / "split.json", dict(protocols=rows, summary=quality_comparison(rows, "odd", "even")))
    report = {k: extended_panel(out, inputs, k) for k in ("later", "scanner")}
    seal(out / "coverage.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("phantom", type=Path)
    parser.add_argument("inputs", nargs=5, type=Path)
    run(**vars(parser.parse_args()))
