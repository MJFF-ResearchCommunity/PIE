"""Local MRBrainS18 v1 external validation. Never release individual records."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha1,sha256
import json
from pathlib import Path
import re
import subprocess
import zipfile

import nibabel as nib
import numpy as np

from pie.imaging.intracranial import (compare_icv,icv_agreement,read_icv_estimate,run_synthseg_icv)


PANELS={"training":(7,"1620779edc3f87bcc489e27daef6a5f3f2fbb67c"),
        "test":(23,"15cd89cd8ff8c06be1fd93197d8f9ff96d7674a3")}


def file_digest(path,algo=sha256):
    value=algo()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b""):
            value.update(chunk)
    return value.hexdigest()


def archive_rows(root,panel):
    n,checksum=PANELS[panel]
    path=root/(panel+".zip")
    if file_digest(path,sha1)!=checksum:
        raise ValueError("Unverified release")
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
    prefixes=sorted(p[:-len("/pre/reg_T1.nii.gz")] for p in names if p.endswith("/pre/reg_T1.nii.gz"))
    if len(names)!=len(set(names)) or len(set(prefixes))!=n or len(prefixes)!=n:
        raise ValueError("Incomplete input set")
    result={}
    for key in prefixes:
        if not all(key+"/"+name in names for name in ("segm.nii.gz","orig/T1.nii.gz","orig/FLAIR.nii.gz")):
            raise ValueError("Manual label or source file missing")
        result[sha256(("PIE-MRB-v1|"+key).encode()).hexdigest()[:20]]=key
    return dict(sorted(result.items()))


def put(path,b):
    if path.exists():
        if path.read_bytes()!=b:
            raise ValueError("Input or record has changed")
        return
    with path.open("xb") as f:
        f.write(b)


def save(path,obj):
    put(path,json.dumps(obj,sort_keys=True,allow_nan=False).encode())
    print(path.name,file_digest(path),flush=True)


def predict(root,panel,python):
    rows=archive_rows(root,panel)
    out={}
    with zipfile.ZipFile(root/(panel+".zip")) as z:
        for i,(tag,prefix) in enumerate(rows.items()):
            case=root/"icv"/tag
            case.mkdir(mode=0o700,parents=True,exist_ok=True)
            src=case/"input.nii.gz"
            put(src,z.read(prefix+"/pre/reg_T1.nii.gz"))
            img=nib.load(src)
            if img.shape!=(240,240,48) or not np.allclose(img.header.get_zooms(),[.95833,.95833,3],atol=.005):
                raise ValueError("Check aligned acquisition geometry before continuing")
            record=dict(input=file_digest(src))
            dest=case/"estimate"
            try:
                est=(read_icv_estimate(dest) if dest.exists()
                     else run_synthseg_icv(src,dest,python=python,threads=6))
                record.update(**asdict(est),mask=file_digest(dest/"synthseg.nii.gz"),
                              csv=file_digest(dest/"volumes.csv"))
            except (OSError,ValueError,subprocess.SubprocessError,nib.filebasedimages.ImageFileError) as exc:
                record["failure"]=type(exc).__name__
            out[tag]=record
            print(panel,i+1,len(rows),"failure" if "failure" in record else "ok",flush=True)
    save(root/(panel+"-icv.json"),out)


def _fingerprint(image,need_correlation):
    img=nib.as_closest_canonical(image)
    data=np.ascontiguousarray(img.dataobj,dtype="<f4")
    if not np.isfinite(data).all() or data.std()==0:
        raise ValueError("Invalid comparison image")
    identity=(data.shape,sha256(memoryview(data).cast("B")).hexdigest())
    if not need_correlation:
        return identity,None
    vect=data.ravel()-data.mean()
    return identity,vect/np.linalg.norm(vect)


def overlap(root,previous):
    old=sorted((previous/"test"/"Utrecht").glob("*/orig/FLAIR.nii.gz"))
    if len(old)!=30:
        raise ValueError("Expected 30 Utrecht comparison pairs")
    orig_t1={_fingerprint(nib.load(f.with_name("3DT1.nii.gz")),False)[0] for f in old}
    orig_flair=[_fingerprint(nib.load(f),True) for f in old]
    comparison={}
    seen=[]
    for panel in PANELS:
        counts=Counter()
        rows=archive_rows(root,panel)
        maximum=-1.
        with zipfile.ZipFile(root/(panel+".zip")) as z:
            for tag,prefix in rows.items():
                case=root/"icv"/tag
                case.mkdir(mode=0o700,parents=True,exist_ok=True)
                observed=[]
                for name in ["T1","FLAIR"]:
                    src=case/("orig_"+name+".nii.gz")
                    put(src,z.read(prefix+"/orig/"+name+".nii.gz"))
                    observed.append(_fingerprint(nib.load(src),name=="FLAIR"))
                (key,_),(fk,v)=observed
                seen.append((panel,key))
                counts["t1_exact"]+=int(key in orig_t1)
                counts["flair_exact"]+=int(any(k==fk for k,_ in orig_flair))
                corr=[float(v@w) for (k,w) in orig_flair if k[0]==fk[0]]
                counts["comparable_flair_pairs"]+=len(corr)
                if corr:
                    maximum=max(maximum,max(corr))
                    counts["flair_at_least_0995"]+=int(max(corr)>=.995)
        comparison[panel]=dict(n=len(rows),max_correlation=maximum,**counts)
    totals=Counter(k for _,k in seen)
    for panel,d in comparison.items():
        d["duplicate_study_images"]=sum(totals[k]>1 for p,k in seen if p==panel)
        d["clear"]=bool(d["comparable_flair_pairs"]==30*d["n"] and
                         not any(d[k] for k in ("duplicate_study_images","t1_exact","flair_exact","flair_at_least_0995")))
    return comparison


def summary(rows):
    rows=sorted(rows,key=lambda r:r["tag"])
    complete=[r for r in rows if "failure" not in r]
    out=dict(available=len(complete),expected=len(rows),
             issues=dict(Counter(r["failure"] for r in rows if "failure" in r)))
    if len(complete)>=2:
        for target in ("standard","include_other"):
            metrics=icv_agreement([r["total_mm3"] for r in complete],[r[target]["manual_mm3"] for r in complete])
            metrics["median_dice"]=float(np.median([r[target]["dice"] for r in complete]))
            out[target]=metrics
    return out


def decision(test,clear):
    if not clear or test["available"]!=23 or test["expected"]!=23:
        return "inconclusive"
    m=test["standard"]
    passed=(m["mdape"]<=5 and m["mdape_ci95"][1]<=7.5 and abs(m["mean_error_pct"])<=3
            and m["ccc"] is not None and m["ccc"]>=.90 and m["ccc_estimable"]>=9500
            and m["within10"]>=.9*m["n"])
    return "pass" if passed else "fail"


def score(root,record):
    panels={}
    allrows=[]
    for panel in PANELS:
        ledger=root/(panel+"-icv.json")
        if file_digest(ledger)!=record[panel]:
            raise ValueError("Unfrozen predictions")
        rows=json.loads(ledger.read_text())
        paths=archive_rows(root,panel)
        if set(paths)!=set(rows):
            raise ValueError("Changed case set")
        with zipfile.ZipFile(root/(panel+".zip")) as z:
            for tag,r in rows.items():
                r["tag"]=tag
                if "failure" in r:
                    continue
                case=root/"icv"/tag
                src=case/"input.nii.gz"
                mask=case/"estimate"/"synthseg.nii.gz"
                if (file_digest(src)!=r["input"] or file_digest(mask)!=r["mask"]
                        or file_digest(mask.with_name("volumes.csv"))!=r["csv"]):
                    raise ValueError("Changed prediction or input")
                ref=case/"reference.nii.gz"
                put(ref,z.read(paths[tag]+"/segm.nii.gz"))
                try:
                    for target,labels in [("standard",range(1,10)),("include_other",range(1,11))]:
                        r[target]=compare_icv(src,ref,mask,labels,allowed=range(11))
                except (OSError,ValueError,nib.filebasedimages.ImageFileError) as exc:
                    r["failure"]="reference "+type(exc).__name__
        panels[panel]=summary(rows.values())
        allrows.extend(rows.values())
    panels["combined"]=summary(allrows)
    panels["decision"]=decision(panels["test"],record["overlap"]["test"]["clear"])
    return panels


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=["training","test","overlap","score"])
    p.add_argument("root",type=Path)
    p.add_argument("--python",type=Path)
    p.add_argument("--previous",type=Path)
    p.add_argument("--record",type=Path)
    a=p.parse_args()
    if a.step in PANELS:
        predict(a.root,a.step,a.python)
    elif a.step=="overlap":
        print(json.dumps(overlap(a.root,a.previous),indent=2,allow_nan=False))
    else:
        print(json.dumps(score(a.root,json.loads(a.record.read_bytes())),indent=2,allow_nan=False))
