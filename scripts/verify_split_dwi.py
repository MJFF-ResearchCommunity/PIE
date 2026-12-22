"""Audit public b-value files in releases with both bands anywhere in a prior screen."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

from external_open_inputs import checked, listing

LISTINGS = {
    "ds001499": "76ef41bf11ad12cf7e57308700d4384fa07c326d01b486f0e3b23f7f65efe21a",
    "ds004024": "b785caefd7db4e78a3d10e604db491c2a5119e3fa4b71113bf4c0c6445d43b91",
    "ds004305": "39f42244250baef4568e51ebc5a823d769015e59080765e6e3260c690a08c05f",
    "ds004498": "bc4c87fcbfac9a40fcb2b74f82dccebc1e1c688c355a8a588f546dd962904d8c",
    "ds004710": "34c7c9da008a54b76ad6e71a6e7d2fe24e32e9bf15509c6b74dcc173e48eb1fd",
    "ds005360": "01e24570f6c502311f12add4fb9c0ec4d5f64031cce1a0e20cbf9102bb75296b",
    "ds005664": "0681a1f83c16bad99e18ccf9e094592b583e9c05d0bfc6e1649d8b124b13f3db",
    "ds006072": "034e5a1f37477585691463b2d76a07f53e34e74055d2638f901e11caf301a7e4",
    "ds006445": "e4c866e2c313189ff61d31d2be7242cb5305a177a4869aa22de50718ab511c49",
    "ds008162": "927394c81bbe4d1741d1a6d33046be324d7ebd45138e04663ad6e6827040f2f5",
}

# Additional releases at the previous 16-file sampling cap or with
# >=32 measurements in either band and no initial dual-band indication.
EXTENDED = {
    "ds001021": "7e35768df4f361c30af201d1506e75978fb1382834328c53dd86cce16810060d",
    "ds002634": "737abf35c39f2b15d7d41599ef92f780481130b9b92fd781614aee1d8660eea8",
    "ds003872": "e805994abc3070d460ba135a432e604ab791555eb6350587ffef60fe04757a99",
    "ds003988": "2131c5834077cf90b2bd049c7d9bd2fecf1253aafa70fdf3f6c4c76e8b21a1c3",
    "ds004161": "c9136a3d199646c5fee6b394af97242f1a4167e2c9091323f19d3b86c3c5a985",
    "ds004299": "a93eddc6449083a9d16cdc07d6a70b734e03d13fe8dec162e3250e9589a43534",
    "ds004884": "0baa7e9e53430864a52386320c0fdb66479d6e1a5483f52a209375988127473a",
    "ds004958": "4ff8b7acccfb95145f39e5bb60c960c543f821bb245875c7b270435013b81e1b",
    "ds005026": "a664a82947e000b84472b00c5b2bd68cdb78d339f9a5e947f188211d6650d186",
    "ds005431": "0193f938ec413ddeb6e23a8eafcc507c27e9eedc4330789820775ec806c5127b",
    "ds005572": "3a864b749cb3fad5c2fd1fc6bb1d1d857ba21d13dfb4d82bb6dbfec2813a9992",
    "ds005713": "7538fd385e19bf74dfc760537874ee54d3016e5df2ed81123d029aefd0910894",
    "ds005874": "5bdd9ae4b8b97018061f2574904c1226ec2c9882ccf45c6e8398f2873afe8e65",
    "ds006148": "02917d9295eb7fc29bdec856b47b7d7c8ea17cc60e6ce1c31253a11863b73689",
    "ds006169": "eb9ca97044be505e335b696cb07ed73e691b0dffc750adc5dfa9e26ff03cf032",
    "ds006181": "c4f1a43237df02a12db0be5a581c9ce1632cda36b44b3b1cbf9457916b3f7f01",
    "ds006395": "bdfc1cd52955a54809f070f4006835fb8f022c58c3b4ac97463801ec25c155f7",
    "ds006837": "8b90bb8a2817ba0e7815b31524f60d5ff999a85605f682ed26c9a10bdbf171f2",
    "ds007036": "b48888f148ec73bd93ea98b6d2776ad6b02180bc1350a4594b9114a2c5e5530f",
    "ds007283": "e659f153c81c0a5f3cfa01579ad217bed9e817b556565f54ae293bfff2533498",
    "ds007345": "9fcb7a018d01c0dd5370a3036271905fddb2ce4a1b06e32eb276fb7a7febfcba",
    "ds007739": "60651ac04edfdb08f9f48fd6aab02f1ce2a6a394597d56b74d522855e6c56eca",
    "ds007908": "ddd0177ceb0292053a728fd90ceda66489b692aa1b18cc415719deb70c4ca7a8",
    "ds008771": "4d4934dc076df9a3797b1bfb833a1b81614a5764c11269603fcc66aa8f1afa2e",
    "ds008783": "6b88d42e781977ee534fea737ea9fff06862d38352f928cfc3feca7fe08eafa4",
    "ds009181": "0c3350b0f7141105b8bd9db0fa0a620722ce7055b20a017e962b6ce2fbe23a0a",
}


def bands(raw):
    b = [float(k) for k in raw.decode("utf-8-sig").split()]
    if not b or any(not math.isfinite(x) or x < 0 for x in b):
        raise ValueError("Invalid b-value table")
    return [b.count(0.), sum(abs(x-500.) <= 50. for x in b), sum(abs(x-1500.) <= 50. for x in b)]


def audit(rows):
    """Same-session presence is a lead only. Never add directions across runs."""
    sessions = defaultdict(lambda: [0, 0])
    passing, files, both = 0, 0, 0
    for key, (zeros, low, high) in rows.items():
        files += 1
        passing += int(zeros >= 2 and min(low, high) >= 32)
        both += int(min(low, high) > 0)
        match = re.match(r"^ds\d+/(sub-[^/]+)/(ses-[^/]+)/", key)
        if match and "_acq-spherical" not in key:
            grp = sessions[match.groups()]
            grp[:] = [max(grp[0], low), max(grp[1], high)]
    possible = defaultdict(set)
    for (who, visit), values in sessions.items():
        if min(values) > 0:
            possible[who].add(visit)
    return dict(files=files, both=both, meets_count_floor=passing,
                sessions_with_both=sum(map(len, possible.values())),
                repeated_identifiers=sum(len(s) >= 2 for s in possible.values()))


def run(out, extended=False):
    folder = out / "info"
    folder.mkdir(exist_ok=True)
    report = {}
    for code, lock in (EXTENDED if extended else LISTINGS).items():
        path = folder / (code+".json")
        raw = path.read_bytes() if path.exists() else json.dumps(listing(code), sort_keys=True).encode()
        if hashlib.sha256(raw).hexdigest() != lock:
            raise ValueError("Unexpected public inventory")
        if not path.exists():
            path.write_bytes(raw)
        rows, seen = {}, set()
        for k, spec in json.loads(raw).items():
            if not k.startswith(code+"/sub-") or not k.endswith((".bval", ".bvals")):
                continue
            if spec[0] > 1000000 or not re.fullmatch("[a-f0-9]{32}", spec[1]):
                raise ValueError("Unverified b-value object")
            dest = folder / (spec[1]+".bval")
            if not dest.exists():
                dest.write_bytes(checked(k, spec))
            values = dest.read_bytes()
            if len(values) != spec[0] or hashlib.md5(values).hexdigest() != spec[1]:
                raise ValueError("Changed table")
            rows[k] = bands(values)
            seen.add(spec[1])
        report[code] = dict(audit(rows), distinct_tables=len(seen), inventory=lock)
        print(code, len(rows), flush=True)
    target = out / ("extended.json" if extended else "screen.json")
    data = (json.dumps(report, sort_keys=True)+"\n").encode()
    if target.exists() and target.read_bytes() != data:
        raise ValueError("Existing inventory result differs")
    if not target.exists():
        target.write_bytes(data)
    print(target.name, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--extended", action="store_true", help="Audit the 26 additional candidate releases")
    run(**vars(p.parse_args()))
