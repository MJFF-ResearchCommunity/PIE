"""Render a short looping MP4 of a scan straight from its files: linked slice planes sweeping through the volume.
No viewer and no screen capture are involved, so a clip is a few megabytes and can be re-made from the command.

  labels  an image with a label map wiped in over it (FreeSurfer colour table), e.g. FastSurfer's segmentation
  map     an image through a colour map, e.g. a PET volume through "inferno"
  dti     direction-encoded colour FA fitted from a DWI (red left-right, green front-back, blue up-down)

  python scripts/render_scan_clip.py labels --image S/mri/orig.mgz --labels S/mri/aparc.DKTatlas+aseg.deep.mgz \
      --mask S/mri/mask.mgz --lut $FREESURFER_HOME/FreeSurferColorLUT.txt --out t1_segmentation.mp4 \
      --title "FastSurfer segmentation" --credit "Data: OpenNeuro ds005892 (CC0)"
  python scripts/render_scan_clip.py map --image pet.nii.gz --cmap inferno --planes axial,coronal --out pet.mp4
  python scripts/render_scan_clip.py dti --dwi dwi.nii.gz --bval dwi.bval --bvec dwi.bvec --out dti.mp4

Display convention: every volume is reoriented to RAS first. Axial and coronal panes show the participant's left on
the image's left (marked "L"); the sagittal pane shows the front of the head on the right. Slices keep their physical
proportions. The clip is periodic (the last frame leads into the first), so it loops.

The clip shows whatever the files hold. A head image that has not been skull-stripped shows the face: in outline in
sagittal slices, and the nose and eyes in low axial and front coronal slices. For images of people pass --mask
(labels, map), or leave the sagittal plane out (--planes axial,coronal) and keep to the part above the eyes
(--crop z=0.4:1; check the result). Needs ffmpeg on PATH. This is a display tool: nothing it writes is a measurement.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LAYOUTS = {"portrait": (1080, 1920), "landscape": (1920, 1080), "square": (1080, 1080)}
PLANES = ("axial", "coronal", "sagittal")
BACKGROUND, INK, MUTED, ACCENT = (0, 0, 0), (238, 240, 243), (140, 147, 158), (255, 140, 40)   # black: slices sit in it unframed
CLEAR_LABELS = (2, 41)   # cerebral white matter: left unfilled so the image shows through; its boundary is still drawn


def to_ras(img):
    """Array and voxel sizes (mm) of an image reoriented to RAS+ (axis 0 towards the right, 1 anterior, 2 superior)."""
    img = nib.as_closest_canonical(img)
    return np.asanyarray(img.dataobj), tuple(float(z) for z in img.header.get_zooms()[:3])


def read_lut(path):
    """FreeSurfer colour table -> (max id + 1, 3) uint8 array; ids the file does not list stay black."""
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0].isdigit():
            rows.append((int(parts[0]), int(parts[2]), int(parts[3]), int(parts[4])))
    table = np.zeros((max(r[0] for r in rows) + 1, 3), np.uint8)
    for i, r, g, b in rows:
        table[i] = (r, g, b)
    return table


def grey_rgb(vol, cmap=None, low=0.5, high=99.7):
    """Scalar volume -> uint8 RGB volume: window from percentiles of the non-zero voxels, then grey or a named
    matplotlib colour map."""
    vol = np.nan_to_num(np.asarray(vol, np.float32))
    inside = vol[vol != 0]
    lo, hi = (np.percentile(inside, [low, high]) if inside.size else (0.0, 1.0))
    idx = (np.clip((vol - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    if cmap is None:
        return np.repeat(idx[..., None], 3, axis=-1)
    import matplotlib
    table = (matplotlib.colormaps[cmap](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    out = table[idx]
    out[vol == 0] = 0
    return out


def bounding_box(mask, margin=4):
    """((x0, x1), (y0, y1), (z0, z1)) around the non-zero voxels, grown by a margin and clipped to the volume."""
    if not mask.any():
        return tuple((0, n) for n in mask.shape)
    box = []
    for axis, n in enumerate(mask.shape):
        hit = np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))
        box.append((max(int(hit[0]) - margin, 0), min(int(hit[-1]) + 1 + margin, n)))
    return tuple(box)


def crop_box(box, spec):
    """Keep part of a box: spec like "z=0.4:1" or "x=0.1:0.9,z=0.4:1", fractions of the box along x (left to right),
    y (back to front), z (bottom to top). Used to leave the face or the neck out of a head image."""
    box = list(box)
    for part in filter(None, (p.strip() for p in (spec or "").split(","))):
        axis, _, span = part.partition("=")
        lo, _, hi = span.partition(":")
        a, lo, hi = "xyz".index(axis.strip().lower()), float(lo), float(hi)
        if not 0 <= lo < hi <= 1:
            raise ValueError(f"crop fractions must satisfy 0 <= lo < hi <= 1: {part}")
        b0, b1 = box[a]
        box[a] = (b0 + int(round(lo * (b1 - b0))), max(b0 + int(round(hi * (b1 - b0))), b0 + int(round(lo * (b1 - b0))) + 1))
    return tuple(box)


def cut(vol, plane, index, box):
    """One slice of a RAS volume, cropped to the box and oriented for display (rows top to bottom, columns left to
    right): axial = anterior up, participant's left on the left; coronal = superior up, left on the left; sagittal =
    superior up, anterior on the right."""
    (x0, x1), (y0, y1), (z0, z1) = box
    if plane == "axial":
        s = vol[x0:x1, y0:y1, index]
    elif plane == "coronal":
        s = vol[x0:x1, index, z0:z1]
    else:
        s = vol[index, y0:y1, z0:z1]
    return np.swapaxes(s, 0, 1)[::-1]


def pane_size_mm(plane, box, zooms):
    """Physical (width, height) of a pane's slice."""
    ext = [(hi - lo) * z for (lo, hi), z in zip(box, zooms)]
    return {"axial": (ext[0], ext[1]), "coronal": (ext[0], ext[2]), "sagittal": (ext[1], ext[2])}[plane]


def blend(base, labels, table, wipe=1.0, alpha=0.45, edge=0.95, clear=CLEAR_LABELS):
    """Label colours over an RGB slice, only left of the wipe edge (0 = none, 1 = all). Label boundaries are drawn
    nearly opaque, interiors at `alpha`; labels in `clear` are not filled."""
    out = base.astype(np.float32)
    lab = np.clip(labels, 0, len(table) - 1)
    colour = table[lab].astype(np.float32)
    known = (lab > 0) & colour.any(axis=-1)
    edges = np.zeros(lab.shape, bool)
    across, down = lab[:, :-1] != lab[:, 1:], lab[:-1, :] != lab[1:, :]
    edges[:, :-1] |= across
    edges[:, 1:] |= across
    edges[:-1, :] |= down
    edges[1:, :] |= down
    a = np.where(edges, edge, np.where(np.isin(lab, clear), 0.0, alpha)) * known
    stop = int(round(float(np.clip(wipe, 0, 1)) * lab.shape[1]))
    a[:, stop:] = 0
    out = out * (1 - a[..., None]) + colour * a[..., None]
    if 0 < stop < lab.shape[1]:
        out[:, stop - 1] = 0.35 * out[:, stop - 1] + 0.65 * np.array(ACCENT, np.float32)   # the scan line
    return out.astype(np.uint8)


def sweep(t, seconds, lo, hi, phase=0.0, inset=0.14):
    """Slice index at time t of a periodic sweep between the inset ends of [lo, hi)."""
    a, b = lo + inset * (hi - lo), hi - 1 - inset * (hi - lo)
    u = 0.5 - 0.5 * np.cos(2 * np.pi * (t / seconds + phase))
    return int(round(a + u * (b - a)))


def positions(t, seconds, box, inset=0.14):
    """(i, j, k) of the sagittal, coronal and axial slices at time t; equal at t = 0 and t = seconds. `inset` is the
    share of each extent left out at both ends of a sweep."""
    return (sweep(t, seconds, *box[0], phase=0.5, inset=inset), sweep(t, seconds, *box[1], phase=0.25, inset=inset),
            sweep(t, seconds, *box[2], inset=inset))


def reveal(t, seconds, start=0.10, full=0.30, fade=0.92):
    """(wipe, strength) of the overlay at time t: wiped in between `start` and `full` of the loop, faded out after
    `fade` so the loop closes on the bare image."""
    f = t / seconds
    wipe = float(np.clip((f - start) / (full - start), 0, 1))
    return wipe, float(np.clip((1 - f) / (1 - fade), 0, 1))


def pane_rects(layout, n):
    """Pixel rectangles (x0, y0, x1, y1) of the header, the n panes and the footer."""
    w, h = LAYOUTS[layout]
    head, foot = (int(h * 0.08), int(h * 0.06)) if layout == "portrait" else (int(h * 0.125), int(h * 0.075))
    top, bottom = head, h - foot
    if layout == "portrait" and n > 1:
        split = top + int((bottom - top) * 0.66)
        rects = [(0, top, w, split)] + [(i * w // (n - 1), split, (i + 1) * w // (n - 1), bottom) for i in range(n - 1)]
    elif layout == "square" and n > 1:
        split = top + int((bottom - top) * 0.62)
        rects = [(0, top, w, split)] + [(i * w // (n - 1), split, (i + 1) * w // (n - 1), bottom) for i in range(n - 1)]
    else:
        rects = [(i * w // n, top, (i + 1) * w // n, bottom) for i in range(n)]
    return (0, 0, w, head), rects, (0, bottom, w, h)


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                     # Pillow < 10.1: the fixed bitmap font
        return ImageFont.load_default()


def compose(panes, layout, title="", subtitle="", credit=""):
    """One frame. panes: list of (plane, rgb slice, (width mm, height mm), (fx, fy)): where the other shown planes
    cut this one, as fractions of the pane from its left and top; None for a line that is not drawn."""
    w, h = LAYOUTS[layout]
    canvas = Image.new("RGB", (w, h), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    head, rects, foot = pane_rects(layout, len(panes))
    unit = h / 1920 if layout == "portrait" else h / 1080
    pad = int(36 * unit)
    title_y = int(head[3] * 0.16)
    if title:
        draw.text((pad, title_y), title, font=_font(int(46 * unit)), fill=INK)
    if subtitle:
        draw.text((pad, title_y + int(60 * unit)), subtitle, font=_font(int(26 * unit)), fill=MUTED)
    if credit:
        draw.text((pad, foot[1] + int((foot[3] - foot[1]) * 0.30)), credit, font=_font(int(24 * unit)), fill=MUTED)
    for (plane, rgb, (mm_w, mm_h), cross), (x0, y0, x1, y1) in zip(panes, rects):
        room_w, room_h = x1 - x0 - 2 * pad // 2, y1 - y0 - pad
        scale = min(room_w / mm_w, room_h / mm_h)
        pw, ph = max(int(mm_w * scale), 1), max(int(mm_h * scale), 1)
        img = Image.fromarray(np.ascontiguousarray(rgb)).resize((pw, ph), Image.BICUBIC)
        ox, oy = x0 + (x1 - x0 - pw) // 2, y0 + (y1 - y0 - ph) // 2
        canvas.paste(img, (ox, oy))
        if cross[0] is not None:
            cx = ox + int(cross[0] * (pw - 1))
            draw.line([(cx, oy), (cx, oy + ph - 1)], fill=(70, 78, 90), width=1)
        if cross[1] is not None:
            cy = oy + int(cross[1] * (ph - 1))
            draw.line([(ox, cy), (ox + pw - 1, cy)], fill=(70, 78, 90), width=1)
        small = _font(int(20 * unit))
        draw.text((x0 + pad // 2, y0 + pad // 4), plane.upper(), font=small, fill=MUTED)
        if plane != "sagittal":
            draw.text((ox + 6, oy + ph // 2), "L", font=small, fill=MUTED)
    return np.asarray(canvas)


def frames(base, zooms, box, planes=PLANES, labels=None, table=None, layout="portrait", seconds=12.0, fps=30,
           title="", subtitle="", credit="", crosshair=True, inset=0.14):
    """Yield the clip's frames (uint8, height x width x 3). base: RGB volume in RAS; labels: integer volume or None."""
    n = int(round(seconds * fps))
    for f in range(n):
        t = f / fps
        i, j, k = positions(t, seconds, box, inset)
        wipe, strength = reveal(t, seconds)
        fx = (i - box[0][0]) / max(box[0][1] - box[0][0] - 1, 1)
        fy = (j - box[1][0]) / max(box[1][1] - box[1][0] - 1, 1)
        fz = (k - box[2][0]) / max(box[2][1] - box[2][0] - 1, 1)
        index = {"axial": k, "coronal": j, "sagittal": i}
        # where each other plane cuts a pane: (the plane drawn as a vertical line, its position), (horizontal, position)
        cuts = {"axial": (("sagittal", fx), ("coronal", 1 - fy)), "coronal": (("sagittal", fx), ("axial", 1 - fz)),
                "sagittal": (("coronal", fy), ("axial", 1 - fz))}
        panes = []
        for plane in planes:
            rgb = cut(base, plane, index[plane], box)
            if labels is not None:
                rgb = blend(rgb, cut(labels, plane, index[plane], box), table, wipe, alpha=0.45 * strength, edge=0.95 * strength)
            cross = tuple(at if crosshair and other in planes else None for other, at in cuts[plane])   # only shown planes
            panes.append((plane, rgb, pane_size_mm(plane, box, zooms), cross))
        yield compose(panes, layout, title, subtitle, credit)


def encode(frame_iter, out, layout="portrait", fps=30, crf=18):
    """Pipe frames to ffmpeg (H.264, yuv420p, faststart). Returns the number of frames written."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is not on PATH")
    w, h = LAYOUTS[layout]
    cmd = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = 0
    try:
        for frame in frame_iter:
            proc.stdin.write(np.ascontiguousarray(frame, np.uint8).tobytes())
            n += 1
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"ffmpeg failed writing {out}")
    return n


def colour_fa(data, affine, bvals, bvecs, b_max=1500):
    """Direction-encoded colour FA of a DWI in RAS: (RGB float volume in [0, 1], brain mask, voxel sizes). The tensor
    is fitted (WLS, shells up to b_max) on the image as given, inside a median-Otsu mask of the mean b0: no motion or
    distortion correction, which is enough for a picture and not for a measurement."""
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel, color_fa, fractional_anisotropy
    from dipy.segment.mask import median_otsu

    bvals, bvecs = np.asarray(bvals, float), np.asarray(bvecs, float)
    if bvecs.shape[0] == 3 and bvecs.shape[1] != 3:
        bvecs = bvecs.T
    keep = bvals <= b_max
    data, bvals, bvecs = np.asarray(data, np.float32)[..., keep], bvals[keep], bvecs[keep]
    b0 = data[..., bvals < 50].mean(axis=-1)
    _, mask = median_otsu(b0, median_radius=2, numpass=1)
    fit = TensorModel(gradient_table(bvals, bvecs=bvecs, b0_threshold=50), fit_method="WLS").fit(data, mask=mask)
    rgb = color_fa(np.clip(fractional_anisotropy(fit.evals), 0, 1), fit.evecs) * mask[..., None]
    # to RAS: move the voxel axes, and move the colour channels with them (channel c is the voxel axis c component)
    ornt = nib.orientations.io_orientation(affine)
    rgb = nib.orientations.apply_orientation(rgb, ornt)
    channel = [int(np.flatnonzero(ornt[:, 0] == a)[0]) for a in range(3)]
    rgb = rgb[..., channel]
    mask = nib.orientations.apply_orientation(mask.astype(np.uint8), ornt).astype(bool)
    zooms = np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(axis=0))
    return np.clip(rgb, 0, 1), mask, tuple(float(zooms[c]) for c in channel)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["labels", "map", "dti"])
    ap.add_argument("--image", type=Path, help="labels, map: the image (NIfTI or MGZ)")
    ap.add_argument("--labels", type=Path, help="labels: integer label map on the image's grid")
    ap.add_argument("--lut", type=Path, help="labels: FreeSurfer colour table (FreeSurferColorLUT.txt)")
    ap.add_argument("--mask", type=Path, help="labels, map: show the image only inside this mask (skull-stripped view)")
    ap.add_argument("--cmap", default=None, help="map: matplotlib colour map name (default grey)")
    ap.add_argument("--dwi", type=Path)
    ap.add_argument("--bval", type=Path)
    ap.add_argument("--bvec", type=Path)
    ap.add_argument("--planes", default=",".join(PLANES), help="comma-separated, first = the large pane")
    ap.add_argument("--crop", default="", help='part of the volume to show, as fractions of its extent, e.g. "z=0.4:1" (above the eyes)')
    ap.add_argument("--inset", type=float, default=0.14, help="share of the extent each sweep leaves out at both ends (0 to 0.45)")
    ap.add_argument("--layout", choices=sorted(LAYOUTS), default="portrait")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--title", default="")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--credit", default="", help="data source and licence, drawn at the bottom of every frame")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    planes = tuple(p.strip() for p in a.planes.split(","))
    if not planes or any(p not in PLANES for p in planes):
        ap.error(f"--planes takes any of {', '.join(PLANES)}")
    if not 0 <= a.inset <= 0.45:
        ap.error("--inset must be between 0 and 0.45")

    labels = table = None
    if a.mode == "dti":
        img = nib.load(a.dwi)
        rgb, mask, zooms = colour_fa(img.get_fdata(dtype=np.float32), img.affine, np.loadtxt(a.bval), np.loadtxt(a.bvec))
        base = (np.clip(rgb * 1.5, 0, 1) ** 0.8 * 255).astype(np.uint8)
    else:
        vol, zooms = to_ras(nib.load(a.image))
        mask = vol != 0
        if a.mask:
            mask = to_ras(nib.load(a.mask))[0] > 0
            vol = np.where(mask, vol, 0)
        base = grey_rgb(vol, a.cmap if a.mode == "map" else None)
        if a.mode == "labels":
            labels = to_ras(nib.load(a.labels))[0].astype(np.int32)
            if labels.shape != vol.shape:
                ap.error("--labels must be on the image's grid")
            table = read_lut(a.lut)
            mask = mask | (labels > 0)
    try:
        box = crop_box(bounding_box(mask), a.crop)
    except ValueError as e:
        ap.error(f"--crop: {e}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = encode(frames(base, zooms, box, planes, labels, table, a.layout, a.seconds, a.fps, a.title, a.subtitle, a.credit,
                      inset=a.inset), a.out, a.layout, a.fps)
    print(f"{a.out}: {n} frames, {n / a.fps:.1f} s, {a.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
