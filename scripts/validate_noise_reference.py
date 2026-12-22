"""Check noise proxies against the nine St-Jean et al. acquired phantom settings."""
import argparse
import gzip
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from pie.imaging.noise_reference import noise_comparison, quality_comparison
from prepare_paired_dwi import signature

PLAN = "ddcf317b155e60b754cc55adfdbab47c4171859a800491435f4c0fb9b922184a"
ARCHIVE = "a1a13f5d1aae063ceb5639e8e94b14a5fca267b1be9244c0d220e08fa2ac4264"


def series(archive, mb, sense, *, noise):
    directory = "noisemaps" if noise else mb
    suffix = "_noisemap" if noise else ""
    pattern = re.compile(f"acquired_water_phantom/{directory}/__WIP_dMRI_multib_SENSE{sense}_{mb}"
                         +suffix+r"_\d+_\d+\.nii\.gz")
    names = [name for name in archive.namelist() if pattern.fullmatch(name)]
    if len(names) != 1:
        raise ValueError("Expected one matching phantom series")
    image = nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(names[0])))
    if image.shape != (128, 128, 18, 6 if noise else 45):
        raise ValueError("Incorrect water phantom shape")
    return image, names[0]


def evaluate(archive, mb, sense):
    raw, member = series(archive, mb, sense, noise=False)
    reference, _ = series(archive, mb, sense, noise=True)
    b = np.loadtxt(BytesIO(archive.read(member[:-7]+".bval"))).ravel()
    design = np.repeat([0., .1, 500., 1000., 2000., 3000.], [1, 4, 10, 10, 10, 10])
    if not np.array_equal(np.sort(b), design):
        raise ValueError("Unexpected phantom diffusion schedule")
    if not np.allclose(raw.affine, reference.affine, rtol=0., atol=1.e-4):
        raise ValueError("Acquired noise and diffusion grids differ")
    values = noise_comparison(raw.get_fdata(dtype=np.float32), b, reference.get_fdata(dtype=np.float32))
    return dict(multiband=mb, sense=sense, **values)


def run(out, phantom):
    if signature(out / "noise.md") != PLAN:
        raise ValueError("Noise registration differs")
    if phantom.stat().st_size != 89441118 or signature(phantom) != ARCHIVE:
        raise ValueError("Noise archive differs")
    with ZipFile(phantom) as archive:
        rows = [evaluate(archive, mb, sense) for mb in ("MBNO", "MB2", "MB3") for sense in (1, 2, 3)]
    measures = {k: quality_comparison(rows, k, "center") for k in ("background", "difference")}
    corners = quality_comparison(rows, "background", "corners")
    seal(out / "reference.json", dict(protocols=rows, center=measures, corners=corners))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("phantom", type=Path)
    run(**vars(parser.parse_args()))
