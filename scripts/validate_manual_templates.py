"""Test frozen posterior selections on the Xiao et al. ICBM2009b templates."""
import argparse
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from external_imaging_inputs import retrieve
from external_open_inputs import BASE
from extract_freewater_support import WEIGHTS
from pie.imaging.nigral_manual import downsample_anatomy, manual_sides, score_positions, whole_centers
from pie.imaging.nigral_placement import posterior_core
from pie.imaging.nigral_transfer import aligned_prediction, study_student
from prepare_paired_dwi import signature
from prepare_water_sources import store
from train_nigral_transfer import load_student
from validate_nigral_reference import select_positions
from validate_sparse_dwi import verified_inventory

LOCK = "c8a1f9be11718d506a6122e40af5dbc39cb62c7b6a75c133c6044e8885a60ac0"
TEMPLATES = ("ICBM2009asym", "ICBM2009sym")


@contextmanager
def volume(out, files, name, contrast):
    prefix = f"sub-{name}"
    key = f"ds002016/{prefix}/anat/{prefix}_rez-500um_{contrast}.nii.gz"
    source = out / key
    retrieve((BASE + key, source, *files[key], None))
    with TemporaryDirectory(dir=out) as tmp:
        with source.open("rb") as raw:
            compressed = raw.read(2) == b"\x1f\x8b"
        path = Path(tmp) / "verified.nii"
        with (gzip.open if compressed else open)(source, "rb") as data, path.open("wb") as dest:
            shutil.copyfileobj(data, dest, 1 << 20)
        im = nib.load(path)
        if (im.header.get_xyzt_units()[0] not in ("unknown", "mm") or len(im.shape) != 3
                or not np.allclose(nib.affines.voxel_sizes(im.affine), .5, atol=1.e-5, rtol=0)):
            raise ValueError("Expected the documented 500 µm grid")
        yield im


def predictions(out, files, name, model, reference):
    with volume(out, files, name, "T1w") as image:
        anatomy = downsample_anatomy(image)
        data = dict(shape=np.asarray(image.shape), affine=image.affine)
    return select_anatomy(out, name, anatomy, data, model, reference)


def select_anatomy(out, name, anatomy, data, model, reference):
    """Freeze physical sample locations before reference masks are opened."""
    try:
        patch, tx, quality = aligned_prediction(model, reference, anatomy)
    except (ValueError, RuntimeError) as exc:
        print("Placement failed", name, str(exc)[:120], flush=True)
        return dict(issue="registration", digest=store(out / (name+".npz"), data))
    data.update(transform=tx, centers=whole_centers(patch, reference.affine, tx))
    for size in (2., 2.5):
        for j, (grid, previous) in enumerate(select_positions(patch, reference.affine, size, 96.)):
            prefix = f"{int(size*10)}_{j}_"
            regions, _ = posterior_core(patch, reference.affine, previous["full"].shape, grid, np.eye(4))
            for method in ("full", "fixed"):
                if not np.array_equal(regions[method], previous[method]):
                    raise ValueError("Unexpected change to control samples")
            data[prefix+"grid"] = grid
            data.update({prefix+k: v for k, v in regions.items()})
    return dict(issue="", similarity=float(quality), digest=store(out / (name+".npz"), data))


def score(out, files, name, record):
    path = out / (name+".npz")
    if signature(path) != record["digest"]:
        raise ValueError("Changed blinded selection")
    with np.load(path, allow_pickle=False) as bundle:
        data = {key: bundle[key] for key in bundle.files}
    with volume(out, files, name, "atlas") as image:
        truth, stats = manual_sides(image, left=3, right=4, reference_shape=data["shape"],
                                    reference_affine=data["affine"])
        return score_anatomy(record, data, truth, stats, image.affine)


def score_anatomy(record, data, truth, stats, affine):
    """Apply the same frozen scoring rules to individual and group anatomy."""
    output = dict(manual_mm3=stats["volumes"], issue=record["issue"], grid={})
    if not record["issue"]:
        output["center_mm"] = np.linalg.norm(data["centers"]-stats["centers"], axis=1).tolist()
        output["similarity"] = record["similarity"]
    for size in (2., 2.5):
        methods = {}
        for method in ("full", "fixed", "core"):
            if record["issue"]:
                methods[method] = dict(passed=False, worst=None, positions=[])
                continue
            prefixes = [f"{int(size*10)}_{j}_" for j in (0, 1)]
            positions = [(data[k+method], data[k+"grid"]) for k in prefixes]
            methods[method] = score_positions(positions, truth, affine, data["transform"])
        output["grid"][str(size)] = methods
    return output


def run(out, student, replay=False):
    files = verified_inventory(out, "ds002016", LOCK)
    source = out / "atlas_predictions.json"
    if not replay:
        import torch
        torch.set_num_threads(1)
        model, template = study_student(load_student(student, WEIGHTS))
        records = {name: predictions(out, files, name, model, template) for name in TEMPLATES}
        seal(source, records)
    records = json.loads(source.read_bytes())
    result = {name: score(out, files, name, records[name]) for name in TEMPLATES}
    seal(out / "atlas.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("student", type=Path)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
