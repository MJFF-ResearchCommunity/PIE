"""Train on the published development partition and seal individual predictions before evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import torch

from collect_icv_repeats import seal
from pie.imaging.individual_nigra import (
    CROP, compare_manual, largest_sides, normalized_patch, require_grid, segmenter, training_loss,
)

SEED = 20261220
FOLDERS = {"train": "PDCADxFoundation_Train_Images_Masks_202503331", "val": "val"}
ARCHIVES = {
    "train": "f617e5ab33d72de66457289da8ad768ed17610f8ff6bc36b2686d832fcdc129e",
    "val": "1cb1b86730883ef20648ca3463816b3b3a56c3beddac72eb006f349eed2415ea",
}


def digest(path):
    from hashlib import file_digest
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def cases(root, split):
    path = root / (split + ".zip")
    if digest(path) != ARCHIVES[split]:
        raise ValueError("Archive digest mismatch")
    with ZipFile(path) as archive:
        names = archive.namelist()
    keys = sorted(k.rsplit("/", 1)[0] for k in names if k.endswith("/QSM.nii.gz"))
    if (len(keys) != {"train": 200, "val": 100}[split] or len(set(names)) != len(names)
            or any(k.split("/")[0] != FOLDERS[split] or len(k.split("/")) != 2 for k in keys)):
        raise ValueError("Unexpected split or duplicates")
    return [(path, key) for key in keys]


def independent_training(training, validation):
    """Drop all training records implicated in exact input-file duplication."""
    from collections import defaultdict
    groups = defaultdict(list)
    for batch in (training, validation):
        with ZipFile(batch[0][0]) as archive:
            for path, key in batch:
                for contrast in ("QSM", "NM", "T1"):
                    name = f"{key}/{contrast}.nii.gz"
                    entry = archive.getinfo(name)
                    groups[entry.file_size, entry.CRC].append((path, key, name))
    excluded = set()
    for matches in groups.values():
        if len(matches) < 2:
            continue
        by_hash = defaultdict(list)
        for path, key, name in matches:
            with ZipFile(path) as archive:
                by_hash[sha256(archive.read(name)).digest()].append((path, key))
        for rows in by_hash.values():
            if len(rows) > 1:
                excluded.update(rows)
    return [row for row in training if row not in excluded]


def read(archive, key, contrast):
    data = archive.read(f"{key}/{contrast}.nii.gz")
    raw = gzip.decompress(data)
    return nib.Nifti1Image.from_bytes(raw)


def example(record):
    path, key = record
    channels, affine, mask, hashes = [], None, None, []
    with ZipFile(path) as archive:
        for name in ("QSM", "NM", "T1"):
            image = read(archive, key, name)
            if name == "QSM":
                affine = image.affine
            hashes.append(sha256(np.ascontiguousarray(image.dataobj)).hexdigest())
            channels.append(normalized_patch(image, affine).T)
            del image
        if key.startswith(FOLDERS["train"] + "/"):
            label = read(archive, key, "QSM_mask")
            require_grid(label, affine)
            mask = np.isin(label.dataobj[CROP], [11, 12]).T.copy()
            if not mask.any():
                raise ValueError("Empty training label")
    return np.stack(channels), mask, affine, hashes


def tensors(batch, device):
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(example, batch))
    images, masks, affines, hashes = zip(*results)
    x = torch.from_numpy(np.stack(images)).to(device)
    return x, masks, np.stack(affines), [h for row in hashes for h in row]


def train(root, device):
    batch = independent_training(cases(root, "train"), cases(root, "val"))
    if len(batch) != 195:
        raise ValueError("Unexpected independent training set")
    x, masks, _, hashes = tensors(batch, device)
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate training image")
    y = torch.from_numpy(np.stack(masks)[:, None]).float().to(device)
    net = segmenter().to(device, memory_format=torch.channels_last_3d)
    optim = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, 40, eta_min=.0001)
    history = []
    for epoch in range(40):
        losses = []
        for ids in torch.randperm(len(x)).split(8):
            image, label = x[ids], y[ids]
            flip = torch.rand(len(ids), device=device) < .5
            image[flip] = image[flip].flip(-1)
            label[flip] = label[flip].flip(-1)
            shape = (len(ids), 3, 1, 1, 1)
            image = image * (1 + .04 * torch.randn(shape, device=device))
            image += .025 * torch.randn(shape, device=device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = net(image)
            loss = training_loss(logits, label)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optim.step()
            losses.append(loss.detach())
        schedule.step()
        history.append(float(torch.stack(losses).mean()))
        print("Epoch", epoch+1, history[-1], flush=True)
    target = root / "net.pt"
    if target.exists():
        raise FileExistsError("Use an empty study directory for a fresh fit")
    with target.open("xb") as stream:
        torch.save(dict(state=net.state_dict(), prior=y.mean(0)[0].cpu(), hashes=hashes,
                        ids=[key.split("/")[1] for _, key in batch]), stream)
    seal(root / "fit.json", dict(n=len(x), digest=digest(target), training_loss=history))


def predict(root, device, lock):
    target = root / "net.pt"
    if digest(target) != lock:
        raise ValueError("Model does not match lock")
    data = torch.load(target, map_location="cpu", weights_only=True)
    batch = cases(root, "val")
    if set(data["ids"]) & {key.split("/")[1] for _, key in batch}:
        raise ValueError("Participant overlap between splits")
    x, masks, affines, hashes = tensors(batch, device)
    if (len(hashes) != 3 * len(batch) or len(set(hashes)) != len(hashes)
            or set(data["hashes"]) & set(hashes) or any(m is not None for m in masks)):
        raise ValueError("Image overlap or validation truth loaded")
    net = segmenter()
    net.load_state_dict(data["state"])
    net.to(device).eval()
    with torch.inference_mode():
        prob = torch.cat([net(chunk).sigmoid().cpu() for chunk in x.split(8)])
    individual = np.stack([largest_sides(p[0].numpy().T) for p in prob])
    prior = largest_sides(data["prior"].numpy().T)
    output = root / "predictions.npz"
    with output.open("xb") as stream:
        np.savez_compressed(stream, individual=individual, prior=prior, affines=affines,
                            keys=[key for _, key in batch])
    seal(root / "predicted.json", dict(n=len(batch), digest=digest(output), model=lock))


def score(root, lock):
    from pie.imaging.nigra_evidence import segmentation_report
    target = root / "predictions.npz"
    if digest(target) != lock:
        raise ValueError("Predictions do not match lock")
    batch = cases(root, "val")
    out = {"individual": [], "prior": []}
    with np.load(target, allow_pickle=False) as frozen, ZipFile(batch[0][0]) as archive:
        if [k for _, k in batch] != frozen["keys"].tolist():
            raise ValueError("Unexpected case order")
        individual, prior = frozen["individual"], frozen["prior"]
        for i, (_, key) in enumerate(batch):
            label = read(archive, key, "QSM_mask")
            for method, predicted in (("individual", individual[i]), ("prior", prior)):
                out[method].append(compare_manual(predicted, label, frozen["affines"][i]))
    report = segmentation_report(out, describe_failures=True)
    audit = report["individual"].pop("descriptive")
    report["prior"].pop("descriptive")
    seal(root / "segmentation.json", report)
    seal(root / "descriptive-audit.json", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["train", "predict", "score"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--lock")
    args = p.parse_args()
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.stage == "train":
        train(args.root, args.device)
    elif args.stage == "predict":
        predict(args.root, args.device, args.lock)
    else:
        score(args.root, args.lock)
