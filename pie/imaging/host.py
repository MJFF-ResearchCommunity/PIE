"""host.py — which machine PIE is on, and how each external program will execute there.

PIE's Python code is portable; the programs it calls are not. FreeSurfer 7.4.1, the MATLAB Runtime under CAT12 and the
fMRIPrep / XCP-D / QSIPrep images are published for x86-64 Linux only; FSL also publishes linux-aarch64 (same version,
eddy_cuda included). On an ARM64 host an x86-64 program runs only through a user-mode emulator registered with the
kernel (binfmt_misc: FEX-Emu, QEMU), and then on the CPU alone: a CUDA program cannot reach the GPU that way.

This module reads those facts and reports them per tool: ``native``, ``emulated`` (naming the emulator), ``blocked``
(built for another architecture and nothing registered to run it), ``missing`` (not installed) or ``unknown``. It never
swaps one tool for another: a different tool is a different measurement and needs its own validation.

    python -m pie.imaging.host            # table; exit status 1 if an installed tool cannot execute on this machine
    python -m pie.imaging.host --json     # the record as JSON (``record()``: keep it with a run's manifest)
    python -m pie.imaging.host --libs     # also: shared libraries FreeSurfer's and FSL's programs cannot find

``--libs`` exists because "emulated" is not "works": an emulator brings its own root filesystem, and a library missing
from it stops a program only when a run reaches it (FreeSurfer's talairach registration needs ``libquadmath.so.0``,
which FEX-Emu's Ubuntu 22.04 image does not carry). ``ldd`` cannot see that: under an emulator it answers for the
emulator, not for the program.

Standard library only. ``python -m pie.imaging.host`` imports the ``pie.imaging`` package and so needs PIE's
environment; before one exists, run the file itself with any Python 3: ``python3 pie/imaging/host.py --libs``.
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

PIE_ROOT = Path(__file__).resolve().parents[2]
BINFMT_DIR = Path("/proc/sys/fs/binfmt_misc")
_ALIASES = {"amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64"}
_LOADERS = {"x86_64": "/lib64/ld-linux-x86-64.so.2", "aarch64": "/lib/ld-linux-aarch64.so.1"}   # glibc's, per ABI
# ELF e_machine codes (System V ABI) of the architectures a neuroimaging tool is realistically built for
_ELF_MACHINES = {3: "i386", 21: "ppc64", 22: "s390x", 40: "arm", 62: "x86_64", 183: "aarch64", 243: "riscv64"}
_32BIT = {"i386", "arm"}
_SCAN_LIMIT = 400        # files examined when a tool is given as a folder
GPU_TOOLS = {"fsl_eddy_cuda"}   # programs that need the GPU: emulation cannot give them one


def machine():
    """The host CPU architecture, normalised (``x86_64``, ``aarch64``)."""
    m = platform.machine().lower()
    return _ALIASES.get(m, m)


def is_wsl():
    """True under Windows Subsystem for Linux (the kernel names itself)."""
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def binary_arch(path):
    """What a program file was built for: the name of an ELF's ``e_machine``, ``"script"`` for a ``#!`` file (it runs
    with whichever interpreter the host has), ``None`` when the path is missing, unreadable or neither."""
    try:
        with open(Path(path).resolve(), "rb") as fh:
            head = fh.read(20)
    except OSError:
        return None
    if head[:2] == b"#!":
        return "script"
    if len(head) < 20 or head[:4] != b"\x7fELF":
        return None
    code = int.from_bytes(head[18:20], "little" if head[5] == 1 else "big")
    return _ELF_MACHINES.get(code, f"elf-machine-{code}")


def first_elf(folder):
    """The first ELF file under ``folder`` (sorted walk, at most ``_SCAN_LIMIT`` files): enough to tell what a tool tree
    was built for when its entry point is a shell script, as CAT12's and the MATLAB Runtime's are."""
    seen = 0
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        for name in sorted(files):
            seen += 1
            if seen > _SCAN_LIMIT:
                return None
            p = Path(root) / name
            if binary_arch(p) not in (None, "script"):
                return p
    return None


def _elf_header(arch):
    """The first 20 bytes of a little-endian ELF executable for ``arch``: what a binfmt_misc magic is matched against."""
    code = {name: code for code, name in _ELF_MACHINES.items()}[arch]
    return (bytes([0x7F, 0x45, 0x4C, 0x46, 1 if arch in _32BIT else 2, 1, 1, 0]) + bytes(8)
            + (2).to_bytes(2, "little") + code.to_bytes(2, "little"))


def _handles(entry_text, header):
    """The interpreter of one binfmt_misc entry if it is enabled and its magic (under its mask) matches ``header``."""
    lines = entry_text.splitlines()
    if not lines or lines[0].strip() != "enabled":
        return None
    fields = dict(line.split(" ", 1) for line in lines[1:] if " " in line)
    if "magic" not in fields:                      # an extension-based entry
        return None
    try:
        magic, offset = bytes.fromhex(fields["magic"].strip()), int(fields.get("offset", "0"))
        mask = bytes.fromhex(fields["mask"].strip()) if "mask" in fields else b"\xff" * len(magic)
    except ValueError:
        return None
    chunk = header[offset:offset + len(magic)]
    if len(chunk) < len(magic) or len(mask) < len(magic):
        return None
    if all((c & m) == (g & m) for c, g, m in zip(chunk, magic, mask)):
        return fields.get("interpreter", "").strip() or None
    return None


def emulators(arch="x86_64", binfmt_dir=BINFMT_DIR):
    """Enabled binfmt_misc handlers that execute an ``arch`` ELF on this host, as ``[{"name", "interpreter"}]``; empty
    when there is none or this is not Linux. With more than one, the kernel uses the one registered last, which this
    listing cannot tell: keep a single handler per architecture."""
    try:
        entries = sorted(p for p in Path(binfmt_dir).iterdir() if p.name not in ("register", "status"))
    except OSError:
        return []
    header, found = _elf_header(arch), []
    for entry in entries:
        try:
            interpreter = _handles(entry.read_text(), header)
        except OSError:
            continue
        if interpreter:
            found.append({"name": entry.name, "interpreter": interpreter})
    return found


def tool_paths(env=None):
    """Where PIE's modules look for each external program, from the same environment variables and defaults they use
    (``freesurfer.HOME``, ``dwi.FSLDIR``, ``cat12.CAT12`` / ``cat12.MCR``, ``convert.DCM2NIIX``). ``None`` = not set."""
    env = os.environ if env is None else env
    home = Path(env.get("HOME") or Path.home())
    fsl = Path(env.get("FSLDIR") or home / "fsl")
    fs = env.get("PIE_FREESURFER_HOME")
    return {
        "freesurfer": Path(fs) / "bin" / "mri_convert" if fs else None,
        "fsl": fsl / "bin" / "fslmaths",
        "fsl_eddy_cuda": fsl / "bin" / "eddy_cuda",
        "cat12": Path(env.get("PIE_CAT12") or home / "cat12" / "CAT12.9_R2023b_MCR_Linux"),
        "matlab_runtime": Path(env.get("PIE_MCR") or home / "cat12" / "MCR" / "R2023b"),
        "dcm2niix": Path(env.get("PIE_DCM2NIIX") or PIE_ROOT / "venv_imaging" / "bin" / "dcm2niix"),
        "mrtrix": shutil.which("mrconvert", path=env.get("PATH")),
        "apptainer": shutil.which("apptainer", path=env.get("PATH")),
    }


def probe(path, host=None, binfmt_dir=BINFMT_DIR, gpu=False):
    """How the program at ``path`` (a file, or a folder holding the tool) executes on ``host`` (default: this machine):
    ``{"path", "arch", "mode", "note"}`` with ``mode`` one of native, emulated, blocked, missing, unknown."""
    host = host or machine()
    if path is None or not Path(path).exists():
        return {"path": None if path is None else str(path), "arch": None, "mode": "missing", "note": ""}
    target = first_elf(path) if Path(path).is_dir() else Path(path)
    arch = binary_arch(target) if target is not None else None
    out = {"path": str(path), "arch": arch, "note": ""}
    if arch is None:
        return dict(out, mode="unknown", note="no ELF program found to read the architecture from")
    if arch in ("script", host):
        return dict(out, mode="native")
    handlers = emulators(arch, binfmt_dir)
    if not handlers:
        return dict(out, mode="blocked", note=f"built for {arch}; this host is {host} and no emulator is registered")
    note = "emulated by " + " or ".join(h["name"] for h in handlers)
    if len(handlers) > 1:
        note += " (several handlers registered: the kernel uses the last one registered)"
    if gpu:
        note += "; CPU only: an emulated program cannot use the GPU"
    return dict(out, mode="emulated", note=note)


def fex_rootfs(env=None):
    """FEX-Emu's root filesystem: what ``FEXGetConfig --current-rootfs`` prints, else the ``RootFS`` entry of its
    Config.json (a name under ``<data>/fex-emu/RootFS/``, or a path). ``None`` without FEX. The configuration is the
    answer that counts: ``FEXGetConfig`` asks FEX's server, which runs only while a FEX program does, and prints
    nothing otherwise (exit status 0 all the same)."""
    env = os.environ if env is None else env
    exe = shutil.which("FEXGetConfig", path=env.get("PATH"))
    if exe:
        try:
            out = subprocess.run([exe, "--current-rootfs"], capture_output=True, text=True, timeout=20,
                                 stdin=subprocess.DEVNULL, env=dict(env)).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            out = ""
        if out:
            return Path(out)
    home = Path(env.get("HOME") or Path.home())
    try:
        name = json.loads((Path(env.get("XDG_CONFIG_HOME") or home / ".config") / "fex-emu" / "Config.json").read_text())["Config"]["RootFS"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not name:
        return None
    return Path(name) if Path(name).is_absolute() else (
        Path(env.get("XDG_DATA_HOME") or home / ".local" / "share") / "fex-emu" / "RootFS" / name)


def guest_roots(env=None):
    """Folders an emulator shows a foreign program as ``/``: FEX-Emu's root filesystem, ``$QEMU_LD_PREFIX``; the host's
    own ``/`` last (multiarch libraries live there). Only folders: a compressed FEX image cannot be looked into."""
    env = os.environ if env is None else env
    roots = [Path(r) for r in (fex_rootfs(env), env.get("QEMU_LD_PREFIX")) if r]
    return [r for r in roots if r.is_dir()] + [Path("/")]


def resolve_in_root(root, path):
    """The host path of ``path`` as a program living under ``root`` sees it. Symlinks are followed inside ``root``: an
    absolute link target starts again at ``root``, as it does for the emulated program (FEX's image links
    ``/lib64/ld-linux-x86-64.so.2`` to an absolute path, which read from the host points nowhere). ``None`` if absent."""
    root = Path(root)
    todo = [p for p in PurePosixPath(path).parts if p != "/"]
    cur, hops = root, 0
    while todo:
        part = todo.pop(0)
        if part == "..":
            cur = cur.parent if cur != root else root
            continue
        nxt = cur / part
        if nxt.is_symlink():
            hops += 1
            if hops > 40:
                return None
            target = PurePosixPath(os.readlink(nxt))
            if target.is_absolute():
                cur = root
            todo = [p for p in target.parts if p != "/"] + todo
            continue
        cur = nxt
    return cur if cur.exists() else None


def missing_libraries(program, host=None, env=None, timeout=120):
    """Shared libraries the dynamic loader cannot find for ``program``, asked of the loader the program will really get
    (``ld.so --list``, the question ``ldd`` asks): the host's for a native program, the one inside the emulator's root
    filesystem for a foreign one. Sorted names; the loader may stop at the first, so fix and ask again. ``[]`` when all
    resolve or the file is no dynamic ELF program; ``None`` when no loader for its architecture was found to ask."""
    env = os.environ if env is None else env
    arch = binary_arch(program)
    if arch in (None, "script"):
        return []
    if arch not in _LOADERS:
        return None
    roots = [Path("/")] if arch == (host or machine()) else guest_roots(env)
    loader = next((p for p in (resolve_in_root(r, _LOADERS[arch]) for r in roots) if p), None)
    if loader is None:
        return None
    try:
        # the real file, not a link to it: a loader started by hand takes $ORIGIN (conda's and FSL's run paths) from the
        # path it is given, so a bin/ symlink would look for its libraries beside the link and report them missing
        done = subprocess.run([str(loader), "--list", os.path.realpath(program)], capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL, env=dict(env))
    except (OSError, subprocess.SubprocessError):
        return None
    text = done.stdout + done.stderr
    return sorted(set(re.findall(r"^\s*(\S+) => not found", text, flags=re.M))
                  | set(re.findall(r"error while loading shared libraries: ([^\s:]+)", text)))


def tool_folders(env=None):
    """The program folders ``--libs`` checks: the two tools PIE calls many programs of."""
    env = os.environ if env is None else env
    fs = env.get("PIE_FREESURFER_HOME")
    return {"freesurfer": Path(fs) / "bin" if fs else None,
            "fsl": Path(env.get("FSLDIR") or Path(env.get("HOME") or Path.home()) / "fsl") / "bin"}


def library_report(folder, env=None, workers=8):
    """``missing_libraries`` over every ELF program directly inside ``folder``: ``{"folder", "programs", "not_checked"
    (no loader to ask), "missing": {library: [program names]}}``. FreeSurfer always lists ``libmwlaunchermain.so``: its
    MATLAB-compiled programs (hippocampal subfields and the like, which PIE does not call) need its optional MATLAB
    Runtime."""
    try:
        programs = sorted(p for p in Path(folder).iterdir() if p.is_file() and binary_arch(p) not in (None, "script"))
    except (OSError, TypeError):
        programs = []
    host = machine()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda p: missing_libraries(p, host, env), programs))
    missing = {}
    for program, libs in zip(programs, results):
        for lib in libs or []:
            missing.setdefault(lib, []).append(program.name)
    return {"folder": None if folder is None else str(folder), "programs": len(programs),
            "not_checked": sum(r is None for r in results), "missing": dict(sorted(missing.items()))}


def record(env=None, binfmt_dir=BINFMT_DIR):
    """The host and every external tool's execution mode, JSON-ready: write it next to a run's outputs so a result can
    be tied to the platform that produced it."""
    host = machine()
    return {"machine": host, "platform": platform.platform(), "wsl": is_wsl(),
            "emulators": {a: emulators(a, binfmt_dir) for a in ("x86_64", "aarch64") if a != host},
            "tools": {name: probe(path, host, binfmt_dir, gpu=name in GPU_TOOLS) for name, path in tool_paths(env).items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true", help="print the record as JSON")
    ap.add_argument("--libs", action="store_true",
                    help="also ask the dynamic loader which shared libraries FreeSurfer's and FSL's programs cannot find "
                         "(a few minutes under emulation)")
    args = ap.parse_args(argv)
    rec = record()
    if args.libs:
        rec = dict(rec, libraries={name: library_report(folder) for name, folder in tool_folders().items()})
    if args.json:
        print(json.dumps(rec, indent=1))
    else:
        emu = ", ".join(f"{a}: {'/'.join(h['name'] for h in hs)}" for a, hs in rec["emulators"].items() if hs) or "none"
        print(f"host: {rec['machine']} ({rec['platform']}{', WSL' if rec['wsl'] else ''}); emulators: {emu}")
        for name, p in rec["tools"].items():
            print(f"  {name:<15} {p['mode']:<9} {p['arch'] or '-':<8} {p['path'] or '(not set)'}"
                  + (f"\n  {'':<15} {p['note']}" if p["note"] else ""))
        for name, rep in rec.get("libraries", {}).items():
            unasked = f", {rep['not_checked']} not checked (no loader found to ask)" if rep["not_checked"] else ""
            print(f"libraries, {name}: {rep['programs']} programs in {rep['folder'] or '(not set)'}{unasked}; "
                  + ("none missing" if not rep["missing"] else "missing:"))
            for lib, programs in rep["missing"].items():
                shown = " ".join(programs[:6]) + (f" … (+{len(programs) - 6})" if len(programs) > 6 else "")
                print(f"  {lib:<24} {len(programs):>3} program{'s' if len(programs) != 1 else ''}: {shown}")
    return 1 if any(p["mode"] == "blocked" for p in rec["tools"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
