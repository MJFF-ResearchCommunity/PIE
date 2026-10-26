#!/usr/bin/env bash
# One-time setup for the PIE imaging layer (pie/imaging): a Python 3.12 venv (venv_imaging) holding the validated,
# hash-pinned environment of requirements-imaging.lock (CUDA 12.8) or requirements-imaging-cpu.lock (cpu), the same
# environment CI and docker/Dockerfile install; the pinned FastSurfer checkout; and the Brain Explorer frontend when
# Node.js is installed. Segmentation-only FastSurfer needs no FreeSurfer licence. Safe to re-run: it brings an existing
# venv_imaging back to the lock's versions without removing anything else installed there.
#
#   bash scripts/setup_imaging.sh [cu128|cpu]
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-cu128}" in
  cu128) LOCK=requirements-imaging.lock; BACKEND=cu128 ;;
  cpu) LOCK=requirements-imaging-cpu.lock; BACKEND=cpu ;;
  *) echo "usage: bash scripts/setup_imaging.sh [cu128|cpu]"; exit 1 ;;
esac
command -v uv >/dev/null || { echo "install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh (https://docs.astral.sh/uv/)"; exit 1; }

# Pinned: PIE's T1 validation (FS7 agreement, eTIV) ran on FastSurfer commit d0d7d39 (2.6.0-dev0), the same commit
# docker/Dockerfile builds. The v2.6.0 release is different code (Python 3.14, torch 2.14) and is not validated.
# Each IDP row records the version that produced it (fastsurfer_version). Change the commit only with a re-validation.
FASTSURFER_REF="${PIE_FASTSURFER_REF:-d0d7d39369552f8f8b2f14c06d85a3516d06e4cb}"
if [ ! -d third_party/FastSurfer ]; then
  git init -q third_party/FastSurfer
  git -C third_party/FastSurfer fetch -q --depth 1 https://github.com/Deep-MI/FastSurfer.git "$FASTSURFER_REF"
  git -C third_party/FastSurfer checkout -q FETCH_HEAD
fi
[ -x venv_imaging/bin/python ] || uv venv venv_imaging --python 3.12
uv pip install --python venv_imaging/bin/python --torch-backend "$BACKEND" -r "$LOCK"

if command -v npm >/dev/null; then
  npm --prefix brain-viewer ci && npm --prefix brain-viewer run build
else
  echo "Node.js 18+ not found: skipped the Brain Explorer frontend (install Node.js and re-run this script)"
fi
venv_imaging/bin/python -c "import torch, dcm2niix, pydicom, nibabel; print('imaging venv ready; cuda:', torch.cuda.is_available())"
