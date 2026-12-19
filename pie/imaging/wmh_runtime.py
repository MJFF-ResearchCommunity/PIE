"""Data-free checks for PIE's registered x86-64 WMH deployment."""
import hashlib
from importlib import metadata
import os
from pathlib import Path
import sys
from tempfile import gettempdir

from . import fastsurfer, host

# Reference files from the 18 Dec registration. A checksum identifies a release
# but cannot establish independence of the training data.
REFERENCE_FILES = {
    "mwsc/Truenet_MWSC_FLAIR_T1_axial.pth":
        "c0cf5d42862d1837a438ac62901d7f0a51c0cf841e20d30d37f9013d9cc8d086",
    "mwsc/Truenet_MWSC_FLAIR_T1_coronal.pth":
        "ccbc621c0309185024ffcf87d98a11a492ad4e26bb47c1c53971d7bbcab93c18",
    "mwsc/Truenet_MWSC_FLAIR_T1_sagittal.pth":
        "fa35ec7848d696c54596159f02d1ca224b7bf293b965ebe1e5cdc3637a196f0b",
    "checkpoints/aparc_vinn_axial_v2.0.0.pkl":
        "81ab25ccbfc432cc41fb6089d11ff2a45b5a88e659092096cb1e067269f806b8",
    "checkpoints/aparc_vinn_coronal_v2.0.0.pkl":
        "73813957e83ec99d2c4e22f7854308916ec276d66ab7ed8ef8bf3998ba05e289",
    "checkpoints/aparc_vinn_sagittal_v2.0.0.pkl":
        "edae6262d69526fea39a019f2dfd8df75eb705f8f025b9b97166e3e17b917414",
    "FastSurferCNN/run_prediction.py":
        "7ad43c10c222daefdc61a67d055f0c124131a608f6c2bf1162a475a92b21dcd2",
}
REFERENCE_VERSIONS = {
    "python": "3.12", "truenet": "2.0.2", "fsl": "6.0.7.23", "torch": "2.7.1+cu128",
    "numpy": "2.3.5", "scipy": "1.15.3", "nibabel": "5.4.2", "SimpleITK": "2.5.5", "pandas": "3.0.3",
}


def _digest(path):
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        return None


def _gpu():
    try:
        import torch
        if torch.cuda.is_available():
            dev = torch.cuda.get_device_properties(torch.cuda.current_device())
            return {"device": dev.name, "memory_mib": dev.total_memory // 2**20}
    except (ImportError, OSError, RuntimeError, AssertionError):
        pass
    return None


def _versions(fsl):
    versions = {"python": f"{sys.version_info.major}.{sys.version_info.minor}"}
    for name in REFERENCE_VERSIONS:
        if name == "fsl":
            try:
                versions[name] = (fsl / "etc/fslversion").read_text().strip()
            except OSError:
                versions[name] = None
        elif name != "python":
            try:
                versions[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                versions[name] = None
    return versions


def _arm_kernel():
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return False
    return "CPU implementer" in text or "CPU architecture" in text


def preflight():
    """Inspect FLAIR runtime, including architecture, GPU, tools and model identities.

    Reports no participant information or local paths. A match establishes
    neither physical machine identity nor permissions or numerical equivalence.
    """
    from . import flair

    arch = host.machine()
    fs = fastsurfer.FASTSURFER_HOME
    fsl = Path(flair.FSLDIR or Path.home() / "fsl")
    tools = {name: fsl / "bin" / name for name in
             ("bet", "bet2", "fast", "flirt", "fslmaths", "fslreorient2std", "imcp", "fsl_anat")}
    tools.update({name: flair.BIN / name for name in ("truenet", "prepare_truenet_data")})
    tools.update(python=Path(sys.executable), fastsurfer_python=fastsurfer.PYTHON)
    issues, checksums = [], {}
    if arch != "x86_64" or _arm_kernel():
        issues.append("Native x86-64 required for confirmatory FLAIR")
    if sys.platform != "linux":
        issues.append("Reference deployment uses Linux")
    if not flair.FSLDIR:
        issues.append("FSL installation not detected by PIE")
    detected = {k: host.binary_arch(p) if os.access(p, os.X_OK) else None for k, p in tools.items()}
    for name, kind in detected.items():
        if kind not in ("script", arch):
            issues.append(f"Missing, non-executable or foreign binary: {name}")
    if fastsurfer.PYTHON.parent.resolve() != flair.BIN.resolve():
        issues.append("FastSurfer Python differs from the active imaging environment")
    versions = _versions(fsl)
    for name, want in REFERENCE_VERSIONS.items():
        if versions[name] != want:
            issues.append(f"Expected {name} {want}, found {versions[name]}")
    for rel, expected in REFERENCE_FILES.items():
        root = flair.TRUENET_MODELS if rel.startswith("mwsc/") else fs
        checksums[rel] = _digest(root / rel)
        if checksums[rel] != expected:
            issues.append(f"Missing or changed model file: {rel}")
    for rel in ("recon_surf/N4_bias_correct.py", "FastSurferCNN/segstats.py",
                "FastSurferCNN/config/FreeSurferColorLUT.txt"):
        if not (fs / rel).is_file():
            issues.append(f"FastSurfer missing {rel}")
    if (flair.TRUENET_MODEL, flair.WMH_PROB) != ("mwsc", .5):
        issues.append("Expected TrUE-Net mwsc at probability 0.5")
    if " " in gettempdir():
        issues.append("Set TMPDIR to a directory without spaces")
    gpu = _gpu()
    if gpu is None:
        issues.append("CUDA unavailable to the active Python environment")
    return {"reference_match": not issues, "machine": arch, "wsl": host.is_wsl(), "gpu": gpu,
            "versions": versions, "executables": detected, "sha256": checksums, "issues": issues}
