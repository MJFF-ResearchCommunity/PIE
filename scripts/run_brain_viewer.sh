#!/usr/bin/env bash
set -euo pipefail

PIE_VIEWER_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PIE_VIEWER_ROOT"
PIE_VIEWER_PYTHON="${PIE_VIEWER_PYTHON:-$PIE_VIEWER_ROOT/venv_imaging/bin/python}"

if [[ ! -x "$PIE_VIEWER_PYTHON" ]]; then
  echo "Create venv_imaging first: bash scripts/setup_imaging.sh (or set PIE_VIEWER_PYTHON)."
  exit 1
fi
if ! "$PIE_VIEWER_PYTHON" -c 'import fastapi, uvicorn, nibabel, numpy, scipy, pandas, skimage, SimpleITK' 2>/dev/null; then
  echo "Install viewer dependencies: bash scripts/setup_imaging.sh (or pip install -r pie/imaging/viewer/requirements.txt into $PIE_VIEWER_PYTHON)"
  exit 1
fi
if [[ ! -d brain-viewer/node_modules ]]; then
  npm --prefix brain-viewer ci
fi
npm --prefix brain-viewer run build
# Same arguments as serve, so --repo, --ppmi-dir and --output also shape the plan.
"$PIE_VIEWER_PYTHON" -m pie.imaging.viewer sample-plan --if-missing "$@"
echo "Starting PIE Brain Explorer on http://127.0.0.1 (port 8765 unless --port is given); images and API are served locally."
exec "$PIE_VIEWER_PYTHON" -m pie.imaging.viewer serve "$@"
