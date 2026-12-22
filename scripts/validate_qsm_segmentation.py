"""Evaluate whole-nigra segmentation and locked equal-volume posterior samples."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.nigral_manual import manual_header_views
from pie.imaging.nigral_sampling import MANUAL
from pie.imaging.qsm_evidence import (
    METHODS, anatomical_summary, native_metrics, placement_summary, score_sampling, transfer_dice,
)
from predict_qsm_segmentation import DEVELOPMENT
from prepare_nigral_shift import original, verified
from train_nigral_transfer import PREDICTIONS
from validate_ahead_nigra import source as ahead_source
from validate_ahead_rank import VIEWS
from validate_individual_nigra import cases, read
from validate_musus import reference

FROZEN = "dff88a528fa5079759a2c8954e03056c52192b51e7eb7b600b62a151dac1c8cd"


def ruijin(out, source, previous, frozen):
    control = verified(previous, "limits_ruijin_records",
                       "7025e93988158fc7eb388cdf42c29e62efb3e32ec85cce4e383347d358f305b4")
    teacher = original(source / "predictions.npz", PREDICTIONS)
    files = cases(source, "val")
    if teacher["keys"].tolist() != [k for _, k in files]:
        raise ValueError("Different teacher roster")
    native, sampling = [], []
    with ZipFile(files[0][0]) as archive:
        for i, ((_, key), lock, prior) in enumerate(zip(files, frozen, control, strict=True)):
            data = original(out / "frozen" / f"{i}.npz", lock["digest"])
            manual = read(archive, key, "QSM_mask")
            if not np.array_equal(teacher["affines"][i], data["affine"]):
                raise ValueError("Teacher mapping changed")
            methods = dict(t1=data["t1"], qsm=data["labels"], three=teacher["individual"][i])
            native.append({k: native_metrics(v, manual, data["affine"]) for k, v in methods.items()})
            sampling.append(score_sampling(data, np.asarray(manual.dataobj), manual.affine, MANUAL, prior))
            if (i+1) % 20 == 0:
                print("Scored", i+1, flush=True)
    seal(out / "native_records.json", native)
    seal(out / "sampling_records.json", sampling)
    seal(out / "native.json", anatomical_summary(native, planned=100))
    seal(out / "sampling.json", placement_summary(sampling))


def transfer_case(data, truth, grid, control):
    scores = score_sampling(data, truth, grid, (1, 2), control)
    scores["dice"] = {k: transfer_dice(data[label], data["affine"], data["transform"], truth, grid)
                      for k, label in (("t1", "t1"), ("qsm", "labels"))}
    return scores


def external_report(cases_by_view, views):
    report = dict(n=len(cases_by_view), dice={})
    for name in ("t1", "qsm"):
        x = np.array([[view["dice"][name] for view in case] for case in cases_by_view])
        report["dice"][name] = dict(worst_side=float(x.min()), worst_bilateral=float(x.mean(2).min()))
    for mm in ("20", "25"):
        report[mm] = {}
        for name in (*METHODS, "ceiling", "prior_ceiling"):
            def values(proxy):
                return np.array([[(view[mm]["proxy"] if proxy else view[mm])[name] for view in case]
                                 for case in cases_by_view], float).min((2, 3))
            x = values(False)
            if x.shape != (len(cases_by_view), len(views)):
                raise ValueError("Incomplete header comparisons")
            worst = x.min(axis=1)
            summary = dict(complete=int(np.isfinite(worst).sum()), passed=int((worst >= .75).sum()),
                           by_view=dict(zip(views, (x >= .75).sum(0).tolist(), strict=True)),
                           minimum=float(worst.min()) if np.isfinite(worst).all() else None)
            if name in METHODS:
                proxy = values(True)
                summary["proxy_minimum"] = float(proxy.min()) if np.isfinite(proxy).all() else None
            report[mm][name] = summary
    return report


def transfer(out, prior, previous, frozen):
    controls = verified(previous, "limits_ahead_records",
                        "3471259c6f9c92763ece7ea380574d488c4506f6333a0cfe5aca5431c83a8b51")
    examples = []
    folder = prior / "ahead"
    for i, (lock, old) in enumerate(zip(frozen["ahead"], controls, strict=True), 1):
        data = original(out / "frozen" / f"ahead{i}.npz", lock["digest"])
        with (ahead_source(folder, i) as (t1,), ahead_source(folder, i, qsm=True) as (qsm,),
              ahead_source(folder, i, labels=True) as (left, right)):
            truth, views = manual_header_views(t1, qsm, left, right)
        examples.append([transfer_case(data, truth, views[v]["affine"], item)
                         for v, item in zip(VIEWS, old, strict=True)])
        del truth
    if len(examples) != 3:
        raise ValueError("All three cases required")
    seal(out / "ahead_records.json", examples)
    seal(out / "ahead.json", external_report(examples, VIEWS))
    control = verified(previous, "limits_musus_records",
                       "52f9eb133f28d0a28979b612107f993c65ea3feaf87ee3cfd906f9e838fecc1c")
    selection = verified(previous, "musus_selection",
                         "6da05b65b331b80ac7af455e68a03fd492cf8dad7ec577dd0a65e241a936b4d7")
    atlas = original(previous / "musus.npz", selection["digest"])
    truth, grid, _ = reference(previous, atlas)
    data = original(out / "frozen/musus.npz", frozen["musus"]["digest"])
    single = [[transfer_case(data, truth, grid, control)]]
    seal(out / "musus_records.json", single)
    seal(out / "musus.json", external_report(single, ("atlas",)))


def run(out, source, prior, previous):
    frozen = verified(out, "frozen", FROZEN)
    if frozen["development"] != DEVELOPMENT:
        raise ValueError("Development lock changed")
    ruijin(out, source, previous, frozen["ruijin"])
    transfer(out, prior, previous, frozen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "source", "prior", "previous"):
        p.add_argument(name, type=Path)
    p.add_argument("--academic-research", action="store_true")
    args = p.parse_args()
    if not args.academic_research:
        p.error("MuSus-100 requires noncommercial research use")
    run(args.out, args.source, args.prior, args.previous)
