"""Fit a posterior-centered atlas on the deduplicated anatomical training split."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.anatomical_separation import NeighborAtlas
from pie.imaging.individual_nigra import require_grid
from prepare_paired_dwi import signature
from prepare_water_sources import store
from validate_individual_nigra import cases, independent_training, read

PLANS = {
    "plan": "5e5ada3c16e3793c33da2485ef440fbb5e0f2ceba4340233ce5d3fcbce38bc33",
    "sources": "5ce9dd8275eac6412aac089b607e29e4059d07b9de7c33ff13e257662b4e12f6",
    "human": "3242a1d63b2ba7c791d92aa691c477f59830524889ca89db110dab04e5beefeb",
}


def verify(out):
    if any(signature(out/(name+".md")) != digest for name, digest in PLANS.items()):
        raise ValueError("Changed separation plan")


def load_atlas(out):
    verify(out)
    manifest = json.loads((out/"atlas.json").read_bytes())
    if (signature(out/"atlas.json") != "ac4be7ec383da477795c490a2e4fcc7897e610efb03512e70a3da9861004b7c5"
            or manifest["sha256"] != signature(out/"atlas.npz") or manifest["training"] != 195):
        raise ValueError("Changed spatial templates")
    with np.load(out/"atlas.npz", allow_pickle=False) as data:
        return NeighborAtlas(data["probability"])


def examples(rows):
    with ZipFile(rows[0][0]) as archive:
        for i, (_, key) in enumerate(rows, 1):
            image = read(archive, key, "QSM_mask")
            require_grid(image)
            a = np.asanyarray(image.dataobj)
            if not np.isfinite(a).all() or not np.array_equal(a, a.astype(np.uint8)) or a.max() > 16:
                raise ValueError("Unexpected segmentation codes")
            yield a.astype(np.uint8), image.affine
            if i % 25 == 0:
                print("Training masks", i, flush=True)


def run(out, root):
    verify(out)
    train = independent_training(cases(root, "train"), cases(root, "val"))
    if len(train) != 195:
        raise ValueError("Changed training inventory")
    atlas = NeighborAtlas.fit(examples(train))
    digest = store(out/"atlas.npz", dict(probability=atlas.probability))
    seal(out/"atlas.json", dict(training=len(train), sha256=digest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("root", type=Path)
    run(**vars(parser.parse_args()))
