"""Construct private continuous directional maps on frozen in-vivo scanner pairs."""
import argparse
from pathlib import Path

from nibabel.affines import apply_affine
import numpy as np

from collect_icv_repeats import seal
from coordinate_inputs import LOCKS, _sources
from pie.imaging.nigral_origin import normalize_shell
from pie.imaging.posterior_map import posterior_map
from pie.imaging.regional_signal import UnresolvedRegion
from pie.imaging.signal_map import NativeVolume, peak_metrics, repeat_fields, sphere
from pie.imaging.signal_map_evidence import map_summary, window_sensitivity
from pie.imaging.extended_sampling import extend_acquisition
from prepare_joint_repeats import PANELS, validate_visits
from prepare_paired_dwi import signature
from prepare_water_sources import store
from recover_coordinate_motion import read_locked
from validate_coordinate_coverage import PRIMARY, expanded, corrected_series

PLAN = "e1890eb4ae522b9d8a1f48160263fa746ffcf5449e9564d172de1b65194a6e33"


def scans(panel, coord, paths, wide):
    initial = read_locked(coord/(panel+"_records.json"), PRIMARY[panel])
    inventory = read_locked(paths[0]/(panel+"_inputs.json"), LOCKS[panel])
    validate_visits(inventory, panel)
    for i, (info, (path, _, _)) in enumerate(zip(inventory, _sources(coord, paths, panel), strict=True)):
        file = paths[0]/panel/f"{i}.npz"
        if signature(file) != info["digest"]:
            raise ValueError("Visit archive changed")
        with np.load(file, allow_pickle=False) as sample:
            current = expanded(paths, panel, i, path, sample, initial[i//2]["visits"][i % 2])
            if wide:
                import dataclasses

                from pie.imaging.coordinate_observations import local_series

                native = dataclasses.replace(current, blocks=tuple(local_series(sample, s) for s in (0, 1)))
                raw = np.loadtxt(path.with_name(path.name.split(".nii")[0]+".bval"))
                use = raw[raw != 250] != 1000 if panel == "later" else np.ones(len(raw), bool)
                larger = extend_acquisition(native, sample, corrected_series(paths, panel, i), use, padding=4)
                for small, big in zip(current.blocks, larger.blocks, strict=True):
                    y = big.data.reshape(*big.shape, -1)[2:-2, 2:-2, 2:-2]
                    if not np.array_equal(small.data, y.reshape(small.data.shape)):
                        raise ValueError("Inner field changed")
                current = larger
            anatomy = []
            for side, block in enumerate(current.blocks):
                region = posterior_map(sample["patch"], sample["source_grid"], side, sample["to_source"])
                idx = sample[f"indices{side}"][0]-(4 if wide else 2)+np.indices(block.shape).reshape(3, -1).T
                prior, _, _ = region.design(idx, sample["grid"])
                if not np.array_equal(prior.base[:, 2], block.outside):
                    raise ValueError("Expanded occupancy mismatch")
                anatomy.append((apply_affine(sample["to_source"], region.center), prior.base))
            yield i, current, anatomy


def map_pair(pair, side, panel, wide):
    roi, fractions, volumes, seeds = [], [], [], []
    for i, scan, anatomy in pair:
        block = scan.blocks[side]
        data = normalize_shell(block.data[:, scan.high], block.data[:, scan.b <= 5])
        volumes.append(NativeVolume(block.shape, block.grid, data, scan.axes.anatomy))
        roi.append(anatomy[side][0])
        fractions.append(anatomy[side][1])
        seeds.append([20261223, PANELS[panel], i, side])
    reference = np.mean(roi, axis=0)
    radius = 9 if wide else 6
    anchor, points, fields = repeat_fields(volumes, reference, seeds, radius=radius, trim=2 if wide else 0)
    scores = {k: peak_metrics(field, anchor, points, reference, side, volumes, fractions)
              for k, field in fields.items()}
    private = dict(anchor=anchor, reference=reference, xyz=points, **fields)
    private["valid"] = np.linalg.norm(np.indices((4*radius+1,)*3)*.5-radius, axis=0) <= radius
    if wide:
        scores['anchor'] = anchor.tolist()
    return scores, private


def run(out, coord, paths, wide=False):
    if signature(out/"plan.md") != PLAN:
        raise ValueError("Unknown map protocol")
    key = "wide" if wide else "maps"
    if wide:
        if signature(out/"wide.md") != "23cfb57a7a534c7cbd33a34cba2486d88eee1c31442f2f2b34dc6180a1d07f4f":
            raise ValueError("Unknown sensitivity plan")
        original = read_locked(out/"maps_records.json",
                               "93cdcf8b800fc01087bde05112e202339d1879b43a5e309a4c35f408857cfcff")
    maps = out/key
    maps.mkdir(exist_ok=True)
    records, report = {}, {}
    offsets = sphere(9 if wide else 6)
    reflected = {tuple(v): i for i, v in enumerate(offsets)}
    mirror = [reflected[tuple(v)] for v in offsets*[-1., 1., 1.]]
    for panel, count in PANELS.items():
        rows, complete = [], []
        for i, acquisition, masks in scans(panel, coord, paths, wide):
            if i % 2 == 0:
                first = (i, acquisition, masks)
                continue
            sides, fields = [], []
            for side in (0, 1):
                try:
                    record, data = map_pair([first, (i, acquisition, masks)], side, panel, wide)
                except UnresolvedRegion as exc:
                    sides.append(dict(failure=str(exc)))
                    continue
                store(maps/f"{panel}-{i//2}-{side}.npz", data)
                sides.append(record)
                field = data["primary"][:, :-1].mean(0)
                fields.append(field[mirror] if side == 0 else field)
            rows.append(sides)
            if len(fields) == 2:
                complete.append(np.mean(fields, 0))
            print(panel, len(rows), flush=True)
        records[panel] = rows
        report[panel] = map_summary(rows, count//2)
        if wide:
            report[panel]['sensitivity'] = window_sensitivity(original[panel], rows)
        if complete:
            store(maps/(panel+"-median.npz"), dict(mm=offsets, field=np.median(complete, axis=0)))
    seal(out/(key+"_records.json"), records)
    seal(out/(key+".json"), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("coord", type=Path)
    parser.add_argument("paths", type=Path, nargs=5)
    parser.add_argument("--wide", action="store_true")
    run(**vars(parser.parse_args()))
