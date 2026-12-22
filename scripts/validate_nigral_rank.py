"""Freeze candidate ranks, then score against all 100 prior Ruijin validation cases."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_icv_repeats import seal
from extract_freewater_support import WEIGHTS
from pie.imaging.individual_nigra import normalized_patch, require_grid
from pie.imaging.nigral_rank import fit_contrast_rank, ranked_posterior, soft_prediction, susceptibility_rank
from pie.imaging.nigral_rank_metrics import (
    posterior_comparison, posterior_reference_proxy, rank_comparison, side_containment,
)
from pie.imaging.nigral_reference import sample_count
from pie.imaging.nigral_sampling import MANUAL
from pie.imaging.nigral_transfer import study_student
from prepare_water_sources import store
from train_nigral_transfer import load_student
from validate_individual_nigra import cases, digest, read
from validate_nigral_reference import select_positions, TRANSFER

SCALES = {"20": 2., "25": 2.5}
METHODS = ("core", "soft", "assisted")
CONTROLS = {"20": "da7c9f67e4ff117b8f4d2c2b90fce24a349e3dda4143f4cabd286821d06da510",
            "25": "b5a10ebe4b9e5def87c6b2026325097ab0fbd87accf4b8395da88d50854df176"}


def trained(out):
    file = out / "training.npz"
    if digest(out / "training.json") != "10fd2f5bb8b35d9416b31bce9ce08bd0a61da8c7baa6cd3ed68b311d6bc90691":
        raise ValueError("Changed feature manifest")
    data = json.loads((out / "training.json").read_bytes())
    if digest(file) != data["digest"] or data["cases"] != 195:
        raise ValueError("Changed development features")
    with np.load(file, allow_pickle=False) as features:
        return fit_contrast_rank(features["x"], features["y"])


def choices(patch, affine, soft, contrast=None):
    record = {}
    for mm, size in SCALES.items():
        for j, (grid, old) in enumerate(select_positions(patch, affine, size, 96.)):
            masks, _ = ranked_posterior(patch, affine, old["full"].shape, grid, np.eye(4),
                                        soft=soft, qsm_rank=contrast)
            if not all(np.array_equal(old[k], masks[k]) for k in ("full", "fixed")):
                raise ValueError("Changed physical candidates")
            prefix = mm + "_" + str(j) + "_"
            record[prefix+"grid"] = grid
            for key in ("full", *METHODS):
                if key == "assisted" and contrast is None:
                    continue
                if key != "full":
                    for side in (101, 102):
                        available = np.count_nonzero(old["full"] == side)
                        n = sample_count(grid, 96.)
                        if (np.count_nonzero(masks[key] == side) != (n if available >= n else 0)
                                or np.any(old["full"][masks[key] == side] != side)):
                            raise ValueError("Changed volume or expanded support")
                record[prefix+key] = masks[key]
    return record


def freeze(out, transfer, files):
    import torch

    torch.set_num_threads(1)
    state = load_student(transfer, WEIGHTS)
    model, _ = study_student(state)
    scorer = trained(out)
    path = transfer / "student-predictions.npz"
    if digest(path) != TRANSFER:
        raise ValueError("Changed frozen masks")
    with np.load(path, allow_pickle=False) as data:
        if data["keys"].tolist() != [name for _, name in files]:
            raise ValueError("Different case order")
        masks, affines = data["masks"], data["affines"]
    folder = out / "choices"
    folder.mkdir(exist_ok=True)
    records = []
    with ZipFile(files[0][0]) as archive:
        for i, (_, key) in enumerate(files):
            affine = affines[i]
            t1, qsm = [normalized_patch(read(archive, key, c), affine) for c in ("T1", "QSM")]
            hard, soft = soft_prediction(model, t1)
            if not np.array_equal(hard, masks[i]):
                raise ValueError("Unable to reproduce original hard mask")
            score = susceptibility_rank(scorer, t1, qsm)
            selection = choices(hard, affine, soft, score)
            selection["affine"] = affine
            records.append(store(folder / f"{i}.npz", selection))
            if (i+1) % 10 == 0:
                print("Frozen", i+1, flush=True)
    seal(out / "choices.json", records)


def evaluate(data, truth, ref_grid, transform, codes):
    result = {}
    for mm in SCALES:
        result[mm] = {key: [] for key in METHODS}
        for pos in (0, 1):
            prefix = f"{mm}_{pos}_"
            grid = data[prefix+"grid"]
            for key in METHODS:
                values = []
                roi = data[prefix+key]
                for side, code in enumerate(codes, 101):
                    if np.count_nonzero(roi == side) < sample_count(grid, 96.):
                        values.append(None)
                        continue
                    values.append(side_containment(roi, grid, truth, ref_grid, transform, side=side, code=code))
                result[mm][key].append(values)
    return result


def score(out, prior, files):
    hashes = json.loads((out / "choices.json").read_bytes())
    previous = {}
    for mm, lock in CONTROLS.items():
        path = prior / f"core_{mm}_records.json"
        if digest(path) != lock:
            raise ValueError("Changed prior scores")
        previous[mm] = json.loads(path.read_bytes())
    rows = []
    with ZipFile(files[0][0]) as archive:
        for i, ((_, key), value) in enumerate(zip(files, hashes, strict=True)):
            path = out / "choices" / f"{i}.npz"
            if digest(path) != value:
                raise ValueError("Candidate digest mismatch")
            with np.load(path, allow_pickle=False) as data:
                manual = read(archive, key, "QSM_mask")
                require_grid(manual, data["affine"])
                raw = np.asarray(manual.dataobj)
                if (not np.isfinite(raw).all() or not np.array_equal(raw, np.rint(raw))
                        or raw.min() < 0 or raw.max() > 16):
                    raise ValueError("Invalid manual codes")
                row = evaluate(data, raw, manual.affine, np.eye(4), MANUAL)
                for mm in SCALES:
                    for pos, pair in enumerate(row[mm]["core"]):
                        expected = previous[mm][i][pos]["core"]
                        if expected is None:
                            if None not in pair:
                                raise ValueError("Changed missing side")
                        elif [r["containment"] for r in expected] != pair:
                            raise ValueError("Baseline containment changed")
                rows.append(row)
                del manual, raw
    seal(out / "ruijin_records.json", rows)
    result = {mm: rank_comparison([r[mm] for r in rows], planned=100) for mm in SCALES}
    for comparison in result.values():
        for key in METHODS:
            comparison[key]["target"] = comparison[key]["adequate"] >= 90
    seal(out / "ruijin.json", result)


def posterior_check(out, files):
    """Evaluate only the original frozen selections. No threshold or refitting."""
    for name, lock in (
            ("choices", "fa2bbeb6bfe113b7a95ce935abb207debd5fa3b8695a15014f4cf9e6e16c6a7c"),
            ("limits_ruijin_records", "7025e93988158fc7eb388cdf42c29e62efb3e32ec85cce4e383347d358f305b4"),
            ("limits", "4d861c2f601496fac0b60f48b94b8c1b05d418198ebfe012f550a3f28cf603d7"),
            ("ruijin", "1f3ebfda3db77a3a72246046c1b219aa077c9d05fc0893c6756eda6761b58bdc")):
        if digest(out / (name+".json")) != lock:
            raise ValueError("Changed original results")
    hashes = json.loads((out / "choices.json").read_bytes())
    previous = json.loads((out / "limits_ruijin_records.json").read_bytes())
    rows = []
    with ZipFile(files[0][0]) as archive:
        for i, ((_, key), value, control) in enumerate(zip(files, hashes, previous, strict=True)):
            path = out / "choices" / f"{i}.npz"
            if digest(path) != value:
                raise ValueError("Candidate digest mismatch")
            with np.load(path, allow_pickle=False) as data:
                manual = read(archive, key, "QSM_mask")
                require_grid(manual, data["affine"])
                proxy = posterior_reference_proxy(np.asarray(manual.dataobj), manual.affine, MANUAL)
                row = evaluate(data, proxy, manual.affine, np.eye(4), (1, 2))
                if any(row[k]["assisted"] != control[k]["before_proxy"] for k in SCALES):
                    raise ValueError("Different geometric comparison")
                rows.append(row)
    report = {mm: posterior_comparison([r[mm] for r in rows], planned=100) for mm in SCALES}
    seal(out / "posterior_records.json", rows)
    seal(out / "posterior.json", report)


def run(out, source, transfer, prior, replay=False, posterior=False):
    files = cases(source, "val")
    if posterior:
        return posterior_check(out, files)
    if not replay:
        freeze(out, transfer, files)
    score(out, prior, files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "source", "transfer", "prior"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--posterior", action="store_true", help="Score geometric proxy on locked choices only")
    run(**vars(parser.parse_args()))
