#!/usr/bin/env bash
# Setup for the PIE imaging layer on an ARM64 (aarch64) Linux host, WSL2 included: the counterpart of
# setup_imaging.sh, which assumes x86-64. The pinned versions are the same; what differs is how each program runs:
#   native     the Python environment (requirements-imaging-aarch64.lock, torch on the GPU), FastSurfer's
#              segmentation, FSL (the official installer publishes linux-aarch64 at the same version, eddy_cuda included)
#   emulated   FreeSurfer 7.4.1, published for x86-64 only: through FEX-Emu, on the CPU
# Nothing is swapped for another tool. First run on Ubuntu 24.04 aarch64 under WSL2, 11 Dec 2026.
# STATUS: a trial, not a validated platform. Read "Other CPU architectures" in documentation/imaging.md first.
#
#   sudo bash scripts/setup_imaging_arm64.sh root    # once: system packages, FEX-Emu and its binfmt_misc handler
#   bash scripts/setup_imaging_arm64.sh user         # bridge root filesystem, native FSL, FastSurfer, Python environment
#   bash scripts/setup_imaging_arm64.sh check        # python -m pie.imaging.host --libs
#
# FreeSurfer 7.4.1 itself (the Ubuntu 22 x86-64 build) is installed as on any machine: unpack it to a path without
# spaces and set PIE_FREESURFER_HOME and PIE_FS_LICENSE.
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(uname -m)" = aarch64 ] || { echo "this script is for aarch64 hosts; on x86-64 use scripts/setup_imaging.sh"; exit 1; }
STAGE="${1:-}"
FSL_VERSION="${PIE_FSL_VERSION:-6.0.7.23}"        # the version the DWI and FLAIR validations ran on
FSLDIR="${FSLDIR:-$HOME/fsl}"
FEX_PACKAGE="${PIE_FEX_PACKAGE:-fex-emu-armv8.4}"  # the PPA also builds -armv8.0 and -armv8.2 for older cores
GUEST_SUITE="${PIE_GUEST_SUITE:-jammy}"            # Ubuntu 22.04: FEX's root filesystem, and FreeSurfer 7.4.1's build target
FASTSURFER_REF="${PIE_FASTSURFER_REF:-d0d7d39369552f8f8b2f14c06d85a3516d06e4cb}"   # as setup_imaging.sh: do not change alone

root_stage() {
  [ "$(id -u)" = 0 ] || { echo "the root stage needs root: sudo bash $0 root"; exit 1; }
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q
  # tcsh, bc: FreeSurfer's scripts (they run natively). bzip2: the FSL installer. Compiler, Python, PNG and zlib headers:
  # the pinned packages without an aarch64 wheel (meshpy, neurocombat, dash-cytoscape, antspyx) build from source.
  apt-get install -y -q software-properties-common tcsh bc bzip2 file build-essential python3.12-dev libpng-dev zlib1g-dev \
      squashfs-tools erofs-utils
  add-apt-repository -y ppa:fex-emu/fex
  apt-get update -q
  apt-get install -y -q "$FEX_PACKAGE" fex-emu-binfmt64
  systemctl restart systemd-binfmt 2>/dev/null || true
  echo "x86-64 binfmt_misc handlers:"; ls /proc/sys/fs/binfmt_misc/ | grep -iE 'x86_64' || echo "  none: FEX did not register"
  if [ "$(ls /proc/sys/fs/binfmt_misc/ | grep -ciE 'x86_64')" -gt 1 ]; then
    echo "More than one handler takes x86-64 programs; the kernel uses whichever registered last. Keep one, e.g. to"
    echo "keep qemu-user-static for explicit cross-checks only:"
    echo "  echo -1 > /proc/sys/fs/binfmt_misc/qemu-x86_64 && ln -sf /dev/null /etc/binfmt.d/qemu-x86_64.conf"
  fi
}

# One x86-64 library package from the Ubuntu archive into the bridge's root filesystem, checked end to end: the suite's
# InRelease against the Ubuntu archive keyring on this system, the package index against InRelease, the .deb against
# the index. Only files under the x86-64 library folders are copied.
guest_deb() {
  local pkg="$1" rootfs="$2" base=http://archive.ubuntu.com/ubuntu keyring=/usr/share/keyrings/ubuntu-archive-keyring.gpg
  local work suite want have stanza="" found="" ver file sha deb rel
  work="$(mktemp -d)"
  for suite in "$GUEST_SUITE-updates" "$GUEST_SUITE-security" "$GUEST_SUITE"; do
    curl -fsS -o "$work/InRelease" "$base/dists/$suite/InRelease"
    gpgv --quiet --keyring "$keyring" --output "$work/Release" "$work/InRelease" 2> "$work/gpgv.log" \
        || { echo "signature check failed for $suite"; cat "$work/gpgv.log"; exit 1; }
    want=$(awk '/^SHA256:/{s=1;next} /^[^ ]/{s=0} s && $3=="main/binary-amd64/Packages.xz"{print $1}' "$work/Release")
    curl -fsS -o "$work/Packages.xz" "$base/dists/$suite/main/binary-amd64/Packages.xz"
    have=$(sha256sum "$work/Packages.xz" | cut -d' ' -f1)
    [ -n "$want" ] && [ "$want" = "$have" ] || { echo "package index checksum failed for $suite"; exit 1; }
    # no early exit in awk: with pipefail, xz would die of SIGPIPE and end the script
    stanza=$(xz -dc "$work/Packages.xz" | awk -v p="$pkg" 'BEGIN{RS="";FS="\n"} $1=="Package: " p && !done {print; done=1}')
    rm -f "$work/Release" "$work/InRelease"
    if [ -n "$stanza" ]; then found="$suite"; break; fi
  done
  [ -n "$found" ] || { echo "$pkg: not in the amd64 main index of $GUEST_SUITE"; exit 1; }
  ver=$(echo "$stanza" | sed -n 's/^Version: //p'); file=$(echo "$stanza" | sed -n 's/^Filename: //p')
  sha=$(echo "$stanza" | sed -n 's/^SHA256: //p'); deb="$work/${file##*/}"
  curl -fsS -o "$deb" "$base/$file"
  [ "$(sha256sum "$deb" | cut -d' ' -f1)" = "$sha" ] || { echo "$pkg: .deb checksum failed"; exit 1; }
  dpkg-deb -x "$deb" "$work/x"
  while read -r f; do
    rel="${f#"$work/x/"}"
    case "$rel" in usr/lib/x86_64-linux-gnu/*|lib/x86_64-linux-gnu/*) ;; *) continue ;; esac
    mkdir -p "$rootfs/$(dirname "$rel")"; cp -a "$f" "$rootfs/$rel"
  done < <(find "$work/x" \( -type f -o -type l \) | sort)
  echo "$pkg $ver (amd64, $found, sha256 $sha) added to $rootfs"
  rm -rf "$work"
}

# FEX's root filesystem as its configuration names it, read by pie/imaging/host.py (run as a file: standard library
# only, no environment needed). `FEXGetConfig --current-rootfs` cannot be the test: it answers only while a FEX
# program is running, and prints nothing (exit status 0) otherwise.
fex_rootfs() {
  python3 -c 'import sys; sys.path.insert(0, "pie/imaging"); import host; print(host.fex_rootfs() or "")'
}

user_stage() {
  command -v uv >/dev/null || { echo "install uv first: https://docs.astral.sh/uv/"; exit 1; }
  command -v FEXRootFSFetcher >/dev/null || { echo "FEX-Emu is not installed: sudo bash $0 root"; exit 1; }

  # 1. The bridge's x86-64 root filesystem (Ubuntu 22.04, extracted so that libraries can be added to it)
  local rootfs
  rootfs="$(fex_rootfs)"
  if [ -z "$rootfs" ] || [ ! -d "$rootfs" ]; then
    FEXRootFSFetcher -y -x --distro-name=ubuntu --distro-version=22.04
    rootfs="$(fex_rootfs)"
  fi
  [ -n "$rootfs" ] && [ -d "$rootfs" ] || { echo "FEX has no extracted root filesystem configured (~/.config/fex-emu/Config.json, RootFS)"; exit 1; }
  [ "$(FEXBash -c 'uname -m')" = x86_64 ] || { echo "FEX did not run an x86-64 program"; exit 1; }
  # FreeSurfer's talairach registration (gauss_4dfp, imgreg_4dfp, t4imgs_4dfp, compute_vox2vox) needs libquadmath.so.0,
  # which the FEX image does not carry; FreeSurfer's own Ubuntu package depends on libquadmath0 for the same reason
  [ -e "$rootfs/usr/lib/x86_64-linux-gnu/libquadmath.so.0" ] || guest_deb libquadmath0 "$rootfs"

  # 2. FSL, native. -n: leave shell profiles alone; -r: send no registration.
  if [ ! -s "$FSLDIR/etc/fslversion" ]; then
    local tmp; tmp="$(mktemp -d)"
    curl -fsSL -o "$tmp/fslinstaller.py" https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/releases/fslinstaller.py
    python3 "$tmp/fslinstaller.py" -d "$FSLDIR" -V "$FSL_VERSION" -n -r < /dev/null
    rm -rf "$tmp"
  fi
  [ "$(cat "$FSLDIR/etc/fslversion")" = "$FSL_VERSION" ] || echo "WARNING: $FSLDIR holds FSL $(cat "$FSLDIR/etc/fslversion"), not $FSL_VERSION"

  # 3. FastSurfer at the validated commit (as setup_imaging.sh)
  if [ ! -d third_party/FastSurfer ]; then
    git init -q third_party/FastSurfer
    git -C third_party/FastSurfer fetch -q --depth 1 https://github.com/Deep-MI/FastSurfer.git "$FASTSURFER_REF"
    git -C third_party/FastSurfer checkout -q FETCH_HEAD
  fi

  # 4. The Python environment from the aarch64 lock (hashes verified). Four packages have no aarch64 wheel and compile.
  #    antspyx builds ITK and ANTs (27 min in the trial): its ITK stage takes `j` jobs (about 1.1 GB each), its
  #    wrapper stage CMAKE_BUILD_PARALLEL_LEVEL jobs, and the largest wrapper file alone needs about 5.7 GB: three at
  #    once exhausted 7 GB, and the default (one job per core) would exhaust most machines. Hence one wrapper job
  #    unless told otherwise.
  export j="${PIE_ITK_JOBS:-4}" CMAKE_BUILD_PARALLEL_LEVEL="${PIE_WRAPPER_JOBS:-1}"
  [ -d venv_imaging ] || uv venv venv_imaging --python 3.12
  # sync, as CI does with the CPU lock: exactly the lock's pins; --torch-backend names the index torch 2.7.1+cu128 is on
  uv pip sync --python venv_imaging/bin/python --torch-backend cu128 requirements-imaging-aarch64.lock
  venv_imaging/bin/python -c "import torch, dcm2niix, pydicom, nibabel; print('imaging venv ready; cuda:', torch.cuda.is_available())"
  check_stage
}

check_stage() {   # as a file, so that it also runs before venv_imaging exists
  local py=python3
  [ -x venv_imaging/bin/python ] && py=venv_imaging/bin/python
  FSLDIR="$FSLDIR" "$py" pie/imaging/host.py --libs
}

case "$STAGE" in
  root) root_stage ;;
  user) user_stage ;;
  check) check_stage ;;
  *) sed -n '2,16p' "$0"; exit 2 ;;
esac
