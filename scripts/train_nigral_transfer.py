"""Distill a frozen three-contrast model into a T1-only segmentation model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from collect_icv_repeats import seal
from pie.imaging.individual_nigra import SHAPE, require_grid, segmenter, training_loss
from pie.imaging.nigral_transfer import distillation_targets, scaled_t1, student_predictions, study_student
from validate_individual_nigra import cases, digest, independent_training, read, tensors

TEACHER = "d3e2c8657b2d9f1f55a945cbbd56bbad21345c842d73576d597f43c32f486775"
PREDICTIONS = "2c933df1c0da56913b331ddb973186fb3dfaaf862856a0fc9cb5e68085700e05"
SEED = 20261221


def training_reference(batch):
    accum = np.zeros(SHAPE, dtype=np.float64)
    with ZipFile(batch[0][0]) as archive:
        for _, key in batch:
            image = read(archive, key, "T1")
            require_grid(image)
            accum += scaled_t1(image)
    return torch.tensor(accum / len(batch), dtype=torch.float32)


def fit(root, source, device):
    target = root / "student.pt"
    if target.exists() or digest(source / "net.pt") != TEACHER:
        raise ValueError("Existing output or incorrect teacher")
    state = torch.load(source / "net.pt", map_location="cpu", weights_only=True)
    train = independent_training(cases(source, "train"), cases(source, "val"))
    if len(train) != 195 or [key.split("/")[1] for _, key in train] != state["ids"]:
        raise ValueError("Training roster changed")
    with ThreadPoolExecutor(1) as pool:
        reference = pool.submit(training_reference, train)
        x, masks, affines, hashes = tensors(train, device)
        if hashes != state["hashes"] or len(set(hashes)) != 3 * len(train):
            raise ValueError("Training images changed")
        teacher = segmenter()
        teacher.load_state_dict(state["state"])
        y = distillation_targets(teacher.to(device).eval(), x,
                                 torch.from_numpy(np.stack(masks)[:, None]).to(device))
        x = x[:, 2:3].contiguous()
        model = segmenter(contrasts=1).to(device, memory_format=torch.channels_last_3d)
        optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, 40, eta_min=.0001)
        loss_history = []
        for step in range(40):
            losses = []
            for idx in torch.randperm(len(x)).split(8):
                image, label = x[idx], y[idx]
                flip = torch.rand(len(idx), device=device) < .5
                image[flip] = image[flip].flip(-1)
                label[flip] = label[flip].flip(-1)
                shape = (len(idx), 1, 1, 1, 1)
                image *= 1 + .04 * torch.randn(shape, device=device)
                image += .025 * torch.randn(shape, device=device)
                image += .025 * torch.randn_like(image)
                optim.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    logits = model(image)
                loss = training_loss(logits, label)
                if not torch.isfinite(loss):
                    raise ValueError("Invalid student loss")
                loss.backward()
                optim.step()
                losses.append(loss.detach())
            schedule.step()
            loss_history.append(float(torch.stack(losses).mean()))
            print("Epoch", step+1, loss_history[-1], flush=True)
        template = reference.result()
    with target.open("xb") as f:
        torch.save(dict(state=model.state_dict(), affine=torch.from_numpy(affines[0]),
                        reference=template, ids=state["ids"], hashes=hashes), f)
    seal(root / "student.json", dict(n=len(train), teacher=TEACHER, digest=digest(target),
                                    loss=loss_history, seed=SEED))


def load_student(root, lock):
    path = root / "student.pt"
    if not lock or digest(path) != lock:
        raise ValueError("Student checkpoint differs")
    return torch.load(path, map_location="cpu", weights_only=True)


def predict(root, source, lock, device):
    state = load_student(root, lock)
    batch = cases(source, "val")
    if set(state["ids"]) & {key.split("/")[1] for _, key in batch}:
        raise ValueError("Overlapping partitions")
    x, masks, affines, hashes = tensors(batch, device)
    if (len(hashes) != 300 or len(set(hashes)) != len(hashes) or set(hashes) & set(state["hashes"])
            or any(m is not None for m in masks)):
        raise ValueError("Overlap or label access")
    model, _ = study_student(state)
    predictions = student_predictions(model.to(device), x[:, 2:3].contiguous())
    target = root / "student-predictions.npz"
    with target.open("xb") as f:
        np.savez_compressed(f, masks=predictions, affines=affines, keys=[k for _, k in batch])
    seal(root / "student-predictions.json", dict(n=len(batch), digest=digest(target), model=lock))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("stage", choices=["fit", "predict"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--lock")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.stage == "fit":
        fit(args.root, args.source, args.device)
    else:
        predict(args.root, args.source, args.lock, args.device)
