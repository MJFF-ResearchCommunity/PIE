"""Joint motion, eddy current and susceptibility correction on paired raw data."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path

from collect_icv_repeats import seal
from pie.imaging.water_correction import joint_correction
from prepare_native_water import acquisition, signature, visits


def correct(item):
    root, j, path, threads = item
    dest = root / "correction" / str(j)
    if not (dest / "field.json").exists():
        raise ValueError("Run prepare_native_water first")
    print("Starting joint correction", j, flush=True)
    joint_correction(*acquisition(path), directory=dest, fsl_dir=os.environ["FSLDIR"],
                     raw_is_uncorrected=True, threads=threads)
    return j, signature(dest / "joint.json")


def run(root, jobs, threads, indices):
    rows = visits(root)
    indices = range(len(rows)) if indices is None else indices
    if len(set(indices)) != len(indices) or not set(indices) <= set(range(len(rows))):
        raise ValueError("Invalid visit indices")
    hashes = [None]*len(rows)
    with ProcessPoolExecutor(jobs) as pool:
        for future in as_completed(pool.submit(correct, (root, j, rows[j], threads)) for j in indices):
            i, result = future.result()
            hashes[i] = result
            print("Completed joint correction", i, flush=True)
    if None not in hashes:
        seal(root / "joint.json", hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--indices", nargs="+", type=int)
    args = parser.parse_args()
    run(args.root, args.jobs, args.threads, args.indices)
