"""Acquire the preregistered West China 2D panels into a private study directory."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import zipfile

from clinical_t1_inputs import ROOT, START, SIZE, Slice, directory, get_range, member
from collect_icv_repeats import seal

PATTERN = re.compile(r"2d_acquisitions/(sub-\d+)/anat/\1_desc-(motioncorrupted|artifactfree)_T1w_slice(\d+)\.nii\.gz")


def clinical_inventory(root):
    with zipfile.ZipFile(Slice(directory(root / "motion-dir.bin"), START)) as archive:
        return archive.infolist()


def hash_key(text):
    return sha256(text.encode()).hexdigest()


def selection(source):
    items = clinical_inventory(source)
    prior = {i.filename.split("/")[2] for i in items
             if i.filename.startswith(ROOT + "3d_acquisitions/") and i.filename.endswith(".nii.gz")}
    t1 = [i for i in items if i.filename.startswith(ROOT + "2d_acquisitions/")
          and "_T1w_slice" in i.filename and i.filename.endswith(".nii.gz")]
    ambiguous = {i.filename.split("/")[2] for i in t1 if "_run-" in i.filename or "ses-" in i.filename}
    people = {i.filename.split("/")[2] for i in t1}
    if (len(people), len(prior & people), len(ambiguous - prior)) != (253, 45, 4):
        raise ValueError("Clinical exclusion counts changed")
    people = sorted(people - prior - ambiguous, key=lambda s: hash_key("PIE-motion-2D-v1|" + s))
    split = {s: "fit" if i < 80 else "calibration" if i < 140 else "test"
             for i, s in enumerate(people)}
    rows = {}
    matched = Counter()
    for item in t1:
        if item.filename.split("/")[2] not in split:
            continue
        match = PATTERN.fullmatch(item.filename.removeprefix(ROOT))
        if not match:
            raise ValueError("Unexpected clinical T1 format")
        sub, kind, position = match.groups()
        person = hash_key("PIE-motion-2D-v1|" + sub)
        role = int(kind == "motioncorrupted")
        key = hash_key("PIE-motion-2D-image|" + item.filename)[:24]
        group = hash_key("PIE-motion-2D-acquisition|" + sub + "|" + kind)[:24]
        matched[person, int(position), role] += 1
        rows[key] = dict(person=person, group=group, role=role, split=split[sub],
                         filename=item.filename, position=int(position))
    if (len(rows) != 2576 or len(matched) != len(rows) or
            any(matched[p, s, 1-r] != 1 for p, s, r in matched)
            or len({x["group"] for x in rows.values()}) != 408):
        raise ValueError("Expected one pair per slice position")
    return rows


def blocks(entries):
    """Only coalesce near-adjacent members. The archive can exceed available RAM."""
    groups = []
    for info in sorted(entries, key=lambda e: e.header_offset):
        start = info.header_offset
        stop = min(START, start + info.compress_size + 4096)
        if info.file_size > 4_000_000 or stop <= start or info.flag_bits & 1:
            raise ValueError("Unexpected 2D archive member")
        if groups and start - groups[-1][1] < 1000 and start - groups[-1][0] < 12_000_000:
            groups[-1][1] = stop
            groups[-1][2].append(info.filename)
        else:
            groups.append([start, stop, [info.filename]])
    return groups


def checked_inventory(source, folder):
    rows = selection(source)
    if json.loads((folder / "selection.json").read_text()) != rows:
        raise ValueError("Selection mismatch")
    return rows


def fetch(source, folder, jobs):
    rows = checked_inventory(source, folder)
    fetch_selected(source, folder, jobs, rows)


def fetch_selected(source, folder, jobs, rows):
    """Fetch an already verified private selection of 2D slices."""
    by_name = {v["filename"]: k for k, v in rows.items()}
    entries = [i for i in clinical_inventory(source) if i.filename in by_name]
    path = folder / "partial-archive.zip"
    if not path.exists():
        with path.open("xb") as stream:
            stream.seek(START)
            stream.write(directory(source / "motion-dir.bin"))
    if path.stat().st_size != SIZE:
        raise ValueError("Invalid sparse archive size")
    selected = folder / "slices"
    selected.mkdir(mode=0o700, exist_ok=True)
    def retrieve(block):
        start, stop, names = block
        if not all((selected / (by_name[s] + ".nii.gz")).exists() for s in names):
            payload = get_range(start, stop)
            with path.open("r+b") as stream:
                stream.seek(start)
                stream.write(payload)
        hashes = {}
        with zipfile.ZipFile(path) as z:
            for name in names:
                # zipfile checks its local header, name, decompression and CRC.
                content = z.read(name)
                if len(content) != z.getinfo(name).file_size:
                    raise ValueError("Invalid decoded length")
                key = by_name[name]
                dest = selected / (key + ".nii.gz")
                if dest.exists():
                    if dest.read_bytes() != content:
                        raise ValueError("Changed slice")
                else:
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_bytes(content)
                    tmp.replace(dest)
                hashes[key] = sha256(content).hexdigest()
        return hashes
    result = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for i, hashes in enumerate(pool.map(retrieve, blocks(entries)), 1):
            result.update(hashes)
            if i % 10 == 0:
                print("Verified slices", len(result), flush=True)
    if set(result) != set(rows):
        raise ValueError("Missing requested images")
    seal(folder / "files.json", result)


def reader_table(source, dim):
    item, = (it for it in clinical_inventory(source)
             if it.filename == ROOT + f"subjective_ratings_{dim}.tsv")
    return member(item)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["inventory", "fetch"])
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    if args.mode == "inventory":
        seal(args.folder / "selection.json", selection(args.source))
    else:
        fetch(args.source, args.folder, args.jobs)
