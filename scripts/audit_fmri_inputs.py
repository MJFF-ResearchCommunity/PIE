"""Check PPMI fMRI holdings without loading a BOLD volume or accessing outcomes."""
import argparse
from hashlib import sha256
from pathlib import Path

import pandas as pd

from analyse_fmri_validation import RS, _census, select
from collect_icv_repeats import seal
from pie.imaging.rest_audit import t1_availability
from run_fmri_validation import T1_DESC

P2 = "b8d890b8910c1b2eb9f69891c2941546474ebf6127c74095620f8a96ce260260"


def inventory(selection, sessions, archive, extra):
    if sha256(selection.read_bytes()).hexdigest() != P2:
        raise ValueError("Expected the registered P2 sample")
    draw = pd.read_csv(selection)
    original, before = t1_availability(draw, sessions, archive, pattern=T1_DESC)
    # Supplementary series remain provisional until actual conversion and review.
    ok = (extra.acquisition.eq("3D") & extra.localizer.eq(False)
          & extra.files.gt(0) & extra.spacing.gt(0)
          & extra.desc.str.contains(T1_DESC, case=False, na=False)
          & ~extra.desc.str.contains("flair", case=False, na=False))
    choices = before.merge(extra.loc[ok], on=["patno", "date"], validate="one_to_many")
    choices = choices.drop_duplicates(["patno", "date", "image_id"])
    multi = choices.duplicated(["patno", "date"], keep=False)
    expanded, missing = t1_availability(draw, sessions, pd.concat([archive, choices]), pattern=T1_DESC)
    return (dict(original=original, expanded=expanded, candidates=len(choices),
                 additional_sessions=len(before) - len(missing),
                 ambiguous_sessions=len(choices[multi].drop_duplicates(["patno", "date"])),
                 missing=len(missing)), choices, missing)


def census(path):
    columns = set(pd.read_csv(path, nrows=0).columns)
    required = {"Subject ID", "Study Date", "Description", "Image ID", "Imaging Protocol"}
    if required - columns:
        return dict(ready=False, missing_columns=sorted(required - columns))
    rows = _census(path)
    rows = rows[rows.desc.str.contains(RS, case=False)]
    if (rows.empty or rows.image_id.isna().any() or rows.image_id.duplicated().any()
            or rows.tr.isna().any() or not rows.tr.gt(0).all()):
        return dict(ready=False, issue="Check P1 coverage, TRs and distinct image identifiers")
    if not ((rows.tr - 2.4).abs().lt(.05) | (rows.tr - 2.5).abs().lt(.05)).any():
        return dict(ready=False, issue="No registered P1 strata")
    _, counts = select(rows)
    return dict(ready=True, strata=counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "sessions", "index", "extra", "output"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--census", type=Path)
    args = ap.parse_args()
    result, review, missing = inventory(args.selection, *map(pd.read_csv, (args.sessions, args.index, args.extra)))
    result["p1"] = census(args.census) if args.census else dict(ready=False, issue="Census absent")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    for label, frame in (("review", review), ("missing", missing)):
        path = args.output / (label + ".csv")
        raw = frame.to_csv(index=False).encode()
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError("Use a new output directory for a changed input inventory")
        else:
            with path.open("xb") as f:
                f.write(raw)
            path.chmod(0o600)
    seal(args.output / "inventory.json", result)
