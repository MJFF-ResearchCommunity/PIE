"""Registered Ma clinical T1 transfer study. Private working files must stay local."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from nibabel.filebasedimages import ImageFileError

from clinical_t1_inputs import plan,verify_file
from t1_review_inputs import inventory,files,write_once
from pie.imaging.t1_reliability import fit_t1_review
from pie.imaging.clinical_t1 import transfer_measures,audit_transfer,paired_transfer_summary


def digest_file(path):
    return sha256(path.read_bytes()).hexdigest()


def measure_one(item):
    tag,src,cache=item
    target=cache/(tag+".json")
    digest=digest_file(src)
    if target.exists():
        obj=json.loads(target.read_text())
        if obj["sha256"]!=digest:
            raise ValueError("Source changed")
        return obj
    val=dict(tag=tag,sha256=digest)
    try:
        val.update(transfer_measures(src),issue="")
    except (ValueError,ImageFileError) as exc:
        val.update(issue=type(exc).__name__)
    temp=target.with_suffix(".tmp")
    temp.write_text(json.dumps(val,allow_nan=False))
    temp.replace(target)
    return val


def calibration(folder,cache,pool):
    idx=inventory(files(folder))
    idx=[r for r in idx if r["split"]=="train" and r["task"] in ("standard","headmotion2")]
    if len(idx)!=96:
        raise ValueError("Unexpected source training count")
    todo=[]
    for r in idx:
        path=folder/"scans"/(r["tag"]+"_T1w.nii.gz")
        import hashlib
        size,md5=next(iter(r["objects"].values()))
        if path.stat().st_size!=size or hashlib.md5(path.read_bytes()).hexdigest()!=md5:
            raise ValueError("Calibration input changed")
        todo.append((r["tag"],path,cache))
    measures=pd.DataFrame(pool.map(measure_one,todo))
    if measures.issue.ne("").any():
        raise ValueError("Calibration incomplete")
    source=pd.DataFrame([dict(tag=r["tag"],sub="MR-ART/"+r["sub"],protocol="MR-ART",
                              motion=int(r["task"]=="headmotion2")) for r in idx])
    return source.merge(measures,on="tag",validate="1:1")


def prepare(folder,reference,sequence,jobs):
    cache=folder/"motion-measures"
    cache.mkdir(exist_ok=True)
    todo=[]
    for tag,_,kind,_,item in plan(folder):
        if kind==sequence:
            path=folder/"clinical"/(tag+".nii.gz")
            verify_file(path,item)
            todo.append((tag,path,cache))
    with ProcessPoolExecutor(jobs) as pool:
        source=calibration(reference,cache,pool)
        model=fit_t1_review(source)
        held=pd.DataFrame(pool.map(measure_one,todo))
    ok=held.issue.eq("")
    if ok.any():
        if pd.concat([source.voxel_digest,held.loc[ok,"voxel_digest"]]).duplicated().any():
            raise ValueError("Repeated voxel content requires audit")
        target="Ma-v2/"+sequence
        # One independent acquisition at a time. The blinded IDs carry no patient match information.
        d=held.loc[ok].assign(sub=target+"/"+held.loc[ok,"tag"],protocol=target)
        scores=audit_transfer(model,d,target_protocol=target)
        held["audit_score"]=scores.audit_score
        held["audit_flag"]=scores.audit_flag.astype(int)
    else:
        held["audit_score"]=held["audit_flag"]=np.nan
    output=held[["tag","sha256","issue","audit_score","audit_flag"]].sort_values("tag")
    write_once(folder/(sequence+"-locked.csv"),output.to_csv(index=False).encode())


def score(folder,sequence,expected_hash):
    raw=(folder/(sequence+"-locked.csv")).read_bytes()
    if sha256(raw).hexdigest()!=expected_hash:
        raise ValueError("Need frozen predictions")
    pred=pd.read_csv(BytesIO(raw),dtype={"tag":str})
    roles=pd.DataFrame([dict(tag=tag,sub=person,motion=role) for tag,person,kind,role,_ in plan(folder)
                        if kind==sequence])
    if set(pred.tag)!=set(roles.tag):
        raise ValueError("Missing predictions")
    d=roles.merge(pred,on="tag",validate="1:1")
    result=paired_transfer_summary(d,expected={"T1w":18,"T1ce":120}[sequence])
    if sequence=="T1ce":
        del result["ordering_pass"],result["cutoff_pass"]
    return dict(sequence=sequence,issues=dict(Counter(d.issue.dropna())),**result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["predict","score"])
    p.add_argument("folder",type=Path)
    p.add_argument("sequence",choices=["T1w","T1ce"])
    p.add_argument("--source",type=Path)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--sha256")
    a=p.parse_args()
    if a.mode=="predict":
        prepare(a.folder,a.source,a.sequence,a.jobs)
    else:
        print(json.dumps(score(a.folder,a.sequence,a.sha256),indent=2,allow_nan=False))
