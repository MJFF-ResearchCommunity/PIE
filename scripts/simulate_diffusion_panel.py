"""Fixed heterogeneity check for the optional local free-water estimator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from measure_diffusion_repeats import gradients
from pie.imaging.diffusion_panel import combined_design, local_signal
from pie.imaging.freewater_qc import fit_multishell_checked


def experiment(item):
    b, v = item
    tensor = np.diag([.0011, .0007, .0006])
    truth = np.repeat([.1, .4], 9)
    truth[[4, 13]] = truth[[13, 4]]
    sides = np.repeat([1, 2], 9)
    xyz = np.array([[x, y, z] for z in (-5, 5) for x in (-2.5, 0, 2.5) for y in (-2.5, 0, 2.5)])
    tissue = np.exp(-b * np.einsum("in,ij,jn->n", v, tensor, v))
    ideal = 1000 * ((1 - truth[:, None]) * tissue + truth[:, None] * np.exp(-.003 * b))
    rng = np.random.default_rng(20261219)
    clean = {"original": [], "local": []}
    results = {}
    for _ in range(32):
        re, im = rng.normal(0., 1000 / 30, (2, *ideal.shape))
        y = np.hypot(ideal + re, im)
        clean["original"].append(y)
        clean["local"].append(local_signal(y, b, xyz, sides))
    for key, samples in clean.items():
        out = fit_multishell_checked(np.vstack(samples), b, v)
        keep = out["physical"].reshape(32, len(truth))
        delta = out["f"].reshape(keep.shape) - truth
        result = dict(total=int(keep.size), accepted=int(keep.sum()), bias=float(delta[keep].mean()),
                      mae=float(np.abs(delta[keep]).mean()))
        for name, indices in (("high_center", [4]), ("low_center", [13]),
                              ("low_background", [0, 1, 2, 3, 5, 6, 7, 8]),
                              ("high_background", [9, 10, 11, 12, 14, 15, 16, 17])):
            d = delta[:, indices][keep[:, indices]]
            result[name] = {"n": len(d), "bias": float(d.mean()) if len(d) else None}
        results[key] = result
    return results


def main(root):
    paths = sorted((root / "ds008695/derivatives/preproc").rglob("*_dwi.bval"))
    if len(paths) != 22:
        raise ValueError("Missing corrected gradient tables")
    b, v = gradients(paths[0].with_suffix(""))
    raw = [gradients(sorted((root / "ds008695" / paths[0].parents[1].name / visit).rglob("*AP_dwi.bval"))[0]
                     .with_suffix(""))[0] for visit in ("ses-03", "ses-04")]
    _, bw, vw = combined_design(np.ones((1, len(b))), b, v, raw)
    designs = {"wide": (bw, vw)}
    for scanner in ("Prisma", "Skyra"):
        p = sorted((root / "BQMinded_data").glob("*/" + scanner + "/DKI1_PA.bval"))[0]
        designs[scanner] = gradients(p.with_suffix(""))
    with ProcessPoolExecutor(3) as pool:
        output = dict(zip(designs, pool.map(experiment, designs.values()), strict=True))
    seal(root / "spatial-simulation.json", output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    main(cli.parse_args().root)
