"""Diagnostic for apparent acquisition changes explained by a fixed axis convention."""
import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from human_acquisition_lock import save, study
from pie.imaging.dwi_schedule import compatible_bases
from validate_massive_acquisition import read_table, SESSIONS, SETS


def run(out, raw):
    if sha256((out/"basis.md").read_bytes()).hexdigest() != (
            "ce2f6c8feff7608342b31bd9d9493397a8a87844b86ed954d7ed917301bfc486"):
        raise ValueError("Basis plan changed")
    hashes = study(out, raw, "bmatfiles-all.zip")
    with ZipFile(raw/"bmatfiles-all.zip") as z:
        groups = {k: [read_table(z, f"{s}-{k}") for s in SESSIONS] for k in SETS}
    rows = []
    for k, j in combinations(SETS, 2):
        pooled = [tuple(np.concatenate(x, axis=-1) for x in zip(*groups[v], strict=True)) for v in (k, j)]
        fits = compatible_bases(*pooled)
        single = [compatible_bases(x, y) for x, y in zip(groups[k], groups[j], strict=True)]
        rows.append(dict(sets=[k, j], solutions=fits, blocks=single,
                         consistent=any(all(any(a["matrix"] == f["matrix"] for a in b)
                                            for b in single) for f in fits)))
    result = dict(solutions=[len(r["solutions"]) for r in rows],
                  consistent=sum(r["consistent"] for r in rows),
                  explained=sum(bool(b) for r in rows for b in r["blocks"]),
                  maximum=max((s["maximum"] for r in rows for s in r["solutions"]), default=None))
    save(out, "basis", hashes, rows, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("raw", type=Path)
    args = p.parse_args()
    run(args.out, args.raw)
