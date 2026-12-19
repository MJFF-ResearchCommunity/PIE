"""Locked T1 quality review evaluation. Only aggregate results leave the study."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from external_open_inputs import checked
from t1_review_inputs import STUDY, files, inventory, write_once
from pie.imaging.t1_reliability import (MRIQC, _linear, _template, atlas_alignment,
                                       etiv_consistency, fit_t1_review)
from pie.imaging.t1_review import review_t1_folder

S, M, H = "standard", "headmotion1", "headmotion2"


def table(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Private table changed")
    return pd.read_csv(BytesIO(data))


def derivative(folder, name):
    k = STUDY + "/derivatives/" + name
    return pd.read_csv(BytesIO(checked(k, files(folder)[k])), sep="\t", dtype={"bids_name":str})


def join(rows, aux):
    if len(aux) != len(rows) or not aux.bids_name.is_unique:
        raise ValueError("Expected unique acquired scans")
    keys = aux.bids_name.str.rsplit("/",n=1).str[-1].str.replace(r"\.nii(\.gz)?$", "", regex=True)
    if keys.str.endswith(("_acq-standard", "_acq-headmotion1", "_acq-headmotion2")).all():
        keys = keys + "_T1w"
    if set(keys) != set(rows.name):
        raise ValueError("Unmatched derivative keys")
    return rows.merge(aux.assign(name=keys).drop(columns="bids_name"), on="name", validate="1:1")


def index(folder):
    return pd.DataFrame(inventory(files(folder))).drop(columns="objects").assign(protocol="MR-ART")


def predict(folder, digest):
    d = index(folder)
    raw = table(folder/"measurements.csv",digest)
    if set(raw.tag) != set(d.tag):
        raise ValueError("Incomplete acquisition measurements")
    d = d.merge(raw, on="tag",validate="1:1")
    counts = {"train":96, "test":294}
    train = (d.split=="train") & d.task.isin([S,H])
    test = d.split=="test"
    if train.sum()!=counts["train"] or test.sum()!=counts["test"]:
        raise ValueError("Wrong partition")
    predictions = d.loc[test, ["tag"]].copy()
    for method in ["native","mriqc"]:
        source = d
        if method == "mriqc":
            try:
                source = join(d, derivative(folder,"mriqc-0.16.1/group_T1w.tsv")[["bids_name",*MRIQC]])
                if not source.tag.equals(d.tag):
                    raise ValueError("Order mismatch")
                if not np.isfinite(source.loc[train|test,list(MRIQC)].to_numpy(float)).all():
                    raise ValueError("Incomplete MRIQC inputs")
            except (KeyError, ValueError):
                print("MRIQC comparison unavailable")
                continue
        model = fit_t1_review(source.loc[train].assign(motion=(source.loc[train,"task"]==H).astype(int)),
                              source=method)
        output = model.apply(source.loc[test])
        predictions[method] = output.motion_score
        predictions[method+"_flag"] = output.motion_review.astype(int)
        if method == "mriqc":
            predictions["cjv"] = source.loc[test,"cjv"]
    write_once(folder/"predictions.csv", predictions.to_csv(index=False).encode())


def cluster_auc(frame, column):
    # Aggregate the Mann-Whitney numerator and denominator by person, so that
    # the same bootstrap multiplicity applies to every scan from that person.
    if frame["sub"].isna().any() or not np.isfinite(frame[column].to_numpy(float)).all():
        raise ValueError("Incomplete clusters or predictions")
    ix, ids = pd.factorize(frame["sub"],sort=True)
    poor, good = frame.score.eq(3).values, frame.score.eq(1).values
    if not poor.any() or not good.any():
        return dict(auc=None, ci95=None, estimable=0)
    x = frame[column].to_numpy(float)
    diff = x[poor,None] - x[good][None,:]
    wins = (diff>0) + .5*(diff==0)
    matrix = np.zeros((len(ids),len(ids)))
    np.add.at(matrix,(ix[poor,None],ix[good][None,:]),wins)
    pos, neg = (np.bincount(ix[g],minlength=len(ids)) for g in (poor,good))
    auc = float(matrix.sum()/(pos.sum()*neg.sum()))
    keep = poor|good
    np.testing.assert_allclose(auc,roc_auc_score(poor[keep],x[keep]),atol=1e-12)
    rng = np.random.default_rng(20261219)
    picks = rng.integers(0,len(ids),size=(10000,len(ids)))
    weights = np.zeros_like(picks,dtype=float)
    np.add.at(weights,(np.arange(len(weights))[:,None],picks),1)
    den = (weights@pos) * (weights@neg)
    valid = den>0
    values = np.sum((weights@matrix)*weights,axis=1)[valid]/den[valid]
    ci = np.percentile(values,[2.5,97.5]).tolist() if valid.sum()>=9500 else None
    return dict(auc=auc,ci95=ci,estimable=int(valid.sum()))


def paired(d, column, task):
    pairs = d.pivot(index="sub",columns="task",values=column)[[task,S]].dropna()
    delta = pairs[task]-pairs[S]
    won, lost = int((delta>0).sum()), int((delta<0).sum())
    return dict(n=len(delta),higher=won,ties=len(delta)-won-lost,
                p=float(binomtest(won,won+lost,alternative="greater").pvalue) if won+lost else None)


def performance(d, method):
    out = cluster_auc(d,method)
    col = method+"_flag"
    def flags(key):
        return {str(k): [int(g[col].sum()), len(g)] for k,g in d.groupby(key)}
    result = dict(**out,by_rating=flags("score"),by_instruction=flags("task"),
                  high_vs_still=paired(d,method,H), low_vs_still=paired(d,method,M))
    if out["auc"] is not None:
        result.update(sensitivity=float(d.loc[d.score==3,col].mean()),
                      specificity=float(1-d.loc[d.score==1,col].mean()))
    return result


def evaluate(folder, digest):
    d = index(folder)
    preds = table(folder/"predictions.csv",digest)
    if len(preds)!=294 or set(d.loc[d.split=="test","tag"])!=set(preds.tag):
        raise ValueError("Incomplete predictions")
    held = join(d,derivative(folder,"scores.tsv")[["bids_name","score"]]).query("split=='test'")
    d = held.merge(preds, on="tag",validate="1:1")
    if not d.score.isin([1,2,3]).all() or d["sub"].nunique()!=100:
        raise ValueError("Review held-out label coverage")
    d["score"]=d.score.astype(int)
    results = dict(people=100,scans=len(d),native=performance(d,"native"))
    a=results["native"]
    results["passed"]=bool(a["ci95"] and a["auc"]>=.8 and a["ci95"][0]>.7
                           and a["sensitivity"]>=.8 and a["specificity"]>=.9)
    if "mriqc" in d:
        results.update(mriqc=performance(d,"mriqc"), cjv=cluster_auc(d,"cjv"))
    return results


def audit_panel(folder, ledger, *, mrart=False):
    if mrart:
        rows = [r for r in inventory(files(folder)) if r["etiv"]]
    else:
        rows = json.loads((folder/ledger).read_bytes())
    records = []
    for r in rows:
        base = folder/"fs"/r["tag"]
        result = review_t1_folder(base)
        records.append(dict(sub=r["sub"],task=r["task"] if mrart else r["scanner"],
                            tag=r["tag"],passed=result.complete,review=result.review,
                            problems=result.issues, etiv=result.alignment.etiv_mm3 if result.complete else np.nan))
    return pd.DataFrame(records)


def stress(base_dirs):
    path=Path(os.environ["PIE_FREESURFER_HOME"])/"average"/"mni305.mask.cor.mgz"
    _,ras,(center,_)=_template(str(path.resolve()),path.stat().st_mtime_ns)
    origin=ras[:3,:3]@center + ras[:3,3]
    result={}
    with TemporaryDirectory() as temp:
        copy=Path(temp)/"test.xfm"
        for percent in [-20,-10,10,20]:
            alarms=new=old=0
            for base in base_dirs:
                mask=base/"mri"/"mask.mgz"
                src=base/"mri"/"transforms"/"talairach.xfm"
                a=atlas_alignment(mask,src)
                factor=(1+percent/100)**(-1/3)
                scale=np.eye(4)
                scale[:3,:3]*=factor
                scale[:3,3]=origin*(1-factor)
                moved=scale@_linear(src)
                copy.write_text("Transform_Type = Linear;\nLinear_Transform =\n"+
                                " ".join(map(str,moved[:3].ravel()))+";")
                b=atlas_alignment(mask,copy)
                np.testing.assert_allclose(b.etiv_mm3/a.etiv_mm3,1+percent/100,rtol=1.e-8)
                alarms+=int(b.review)
                new+=int(b.review and not a.review)
                old+=int(a.review)
            result[str(percent)]=dict(n=len(base_dirs),original=old,flagged=alarms,new=new)
    return result


def reliability(frame):
    x=frame.pivot(index="sub",columns="task",values="etiv")[[S,H]].dropna()
    if x.empty:
        return dict(complete_pairs=0,stable=False,warning_pass=None)
    flags=frame.pivot(index="sub",columns="task",values="review").loc[x.index,[S,H]]
    low,high=x.min(axis=1).to_numpy(),x.max(axis=1).to_numpy()
    if not (np.isfinite(high).all() and np.isfinite(low).all() and (low>0).all()):
        raise ValueError("Invalid eTIV")
    gap=(high-low)/low
    pos,neg=gap>.10,gap<=.03
    caught=int(flags.loc[pos].any(axis=1).sum())
    false=int(flags.loc[neg].to_numpy().sum())
    nbad,nstable=int(pos.sum()),int(neg.sum())*2
    detectable=nbad>=8 and nstable>0
    screen=bool(caught>=.8*nbad and false<=.02*nstable) if detectable else None
    draws=np.random.default_rng(20261220).choice(gap,size=(10000,len(gap)),replace=True)
    return dict(complete_pairs=len(gap),median=float(np.median(gap)),
                ci95=np.percentile(np.median(draws,axis=1),[2.5,97.5]).tolist(),
                max_gap=float(gap.max()),median_signed=float(np.median(x[H]/x[S]-1)),
                within3=int(neg.sum()),above10=nbad,detected=caught,consistent_scans=nstable,
                false_flags=false,warning_pass=screen,
                stable=bool(len(gap)==20 and np.median(gap)<=.03 and nbad==0))


def etiv(folder):
    d=audit_panel(folder,None,mrart=True)
    result=reliability(d)
    bases=[folder/"fs"/t for t in d.loc[d.passed & (d.task==S),"tag"]]
    return dict(**result,scans=len(d),passed_scans=int(d.passed.sum()),
                issues=dict(Counter(v for vv in d.problems for v in vv)),simulated=stress(bases),
                by_task={k:dict(n=len(g),complete=int(g.passed.sum()),review=int(g.review.sum()))
                         for k,g in d.groupby("task")})


def travellers(folder,ledger):
    d=audit_panel(folder,ledger)
    spread=[etiv_consistency(g.etiv.to_numpy()) for _,g in d.groupby("sub") if g.passed.all()]
    return dict(scans=len(d),complete_scans=int(d.passed.sum()),review=int(d.review.sum()),
                complete_people=len(spread),spread_status=dict(Counter(c.status for c in spread)),
                median_gap=float(np.median([v.spread for v in spread])) if spread else None,
                max_gap=max((v.spread for v in spread),default=None))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["predict","motion","etiv","travellers"])
    p.add_argument("folder",type=Path)
    p.add_argument("--sha256")
    p.add_argument("--ledger",choices=["locked.json","selection.json"])
    args=p.parse_args()
    if args.task=="predict":
        predict(args.folder,args.sha256)
    else:
        if args.task=="motion":
            out=evaluate(args.folder,args.sha256)
        elif args.task=="etiv":
            out=etiv(args.folder)
        else:
            if not args.ledger or sha256((args.folder/args.ledger).read_bytes()).hexdigest()!=args.sha256:
                raise ValueError("Wrong panel ledger")
            out=travellers(args.folder,args.ledger)
        print(json.dumps(out,indent=2,allow_nan=False))
