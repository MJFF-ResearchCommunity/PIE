"""scripts/render_scan_clip.py on synthetic volumes: orientation, the label wipe, the loop, the layout, the encoder."""
import importlib.util
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("render_scan_clip", Path(__file__).resolve().parents[1] / "scripts" / "render_scan_clip.py")
clip = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clip)


def test_to_ras_reorients_and_keeps_voxel_sizes():
    data = np.zeros((4, 5, 6), np.int16)
    data[0, 0, 0] = 7                                    # the corner at the patient's left, posterior, inferior...
    affine = np.diag([-2.0, 1.0, 3.0, 1.0])              # ...in an LAS image: axis 0 runs right to left
    affine[0, 3] = 6.0
    vol, zooms = clip.to_ras(nib.Nifti1Image(data, affine))
    assert zooms == (2.0, 1.0, 3.0)
    assert vol[3, 0, 0] == 7 and vol.sum() == 7          # world x = +6 is the rightmost RAS index


def test_cut_display_convention():
    vol = np.zeros((6, 8, 10), np.uint8)
    vol[0, 7, 9] = 1                                     # left, anterior, superior voxel of a RAS volume
    box = tuple((0, n) for n in vol.shape)
    axial, coronal, sagittal = (clip.cut(vol, p, i, box) for p, i in (("axial", 9), ("coronal", 7), ("sagittal", 0)))
    assert axial.shape == (8, 6) and axial[0, 0] == 1    # anterior up, participant's left on the left
    assert coronal.shape == (10, 6) and coronal[0, 0] == 1   # superior up, left on the left
    assert sagittal.shape == (10, 8) and sagittal[0, 7] == 1  # superior up, anterior on the right
    rgb = np.repeat(vol[..., None], 3, axis=-1)
    assert clip.cut(rgb, "axial", 9, box).shape == (8, 6, 3)
    cropped = clip.cut(vol, "axial", 9, ((0, 3), (4, 8), (0, 10)))
    assert cropped.shape == (4, 3) and cropped[0, 0] == 1


def test_bounding_box_and_pane_size():
    mask = np.zeros((20, 20, 20), bool)
    mask[5:9, 6:12, 2:3] = True
    assert clip.bounding_box(mask, margin=2) == ((3, 11), (4, 14), (0, 5))
    assert clip.bounding_box(np.zeros((3, 4, 5), bool)) == ((0, 3), (0, 4), (0, 5))
    box = ((0, 10), (0, 20), (0, 30))
    assert clip.pane_size_mm("axial", box, (1, 2, 3)) == (10, 40)
    assert clip.pane_size_mm("coronal", box, (1, 2, 3)) == (10, 90)
    assert clip.pane_size_mm("sagittal", box, (1, 2, 3)) == (40, 90)


def test_crop_box():
    box = ((10, 110), (0, 50), (20, 220))
    assert clip.crop_box(box, "") == box and clip.crop_box(box, None) == box
    assert clip.crop_box(box, "z=0.4:1") == ((10, 110), (0, 50), (100, 220))
    assert clip.crop_box(box, " x=0.1:0.9 , Z=0:0.5") == ((20, 100), (0, 50), (20, 120))
    assert clip.crop_box(((0, 3), (0, 3), (0, 3)), "y=0.5:0.6")[1] == (2, 3)      # never empty
    for bad in ("z=0.6:0.4", "z=-0.1:1", "z=0:1.2"):
        with pytest.raises(ValueError):
            clip.crop_box(box, bad)


def test_read_lut(tmp_path):
    lut = tmp_path / "lut.txt"
    lut.write_text("#No. Label Name: R G B A\n\n0 Unknown 0 0 0 0\n11 Left-Caudate 122 186 220 0\n12   Left-Putamen  236 13 176 0\n")
    table = clip.read_lut(lut)
    assert table.shape == (13, 3) and table.dtype == np.uint8
    assert tuple(table[11]) == (122, 186, 220) and tuple(table[12]) == (236, 13, 176) and not table[5].any()


def test_blend_fills_only_left_of_the_wipe_and_leaves_clear_labels_open():
    table = np.zeros((50, 3), np.uint8)
    table[11], table[2] = (0, 0, 255), (245, 245, 245)
    base = np.full((6, 10, 3), 100, np.uint8)
    labels = np.zeros((6, 10), np.int32)
    labels[1:5, 1:9] = 11
    none = clip.blend(base, labels, table, wipe=0.0)
    assert (none == base).all()
    full = clip.blend(base, labels, table, wipe=1.0)
    assert full[3, 4, 2] > 150 and full[3, 4, 0] < 100           # interior: blue mixed in
    assert full[1, 4, 2] > full[3, 4, 2]                         # boundary drawn stronger than the interior
    assert (full[0] == base[0]).all()                            # background untouched
    half = clip.blend(base, labels, table, wipe=0.5)
    assert (half[:, 5:] == base[:, 5:]).all() and half[3, 2, 2] > 150
    assert tuple(half[3, 4]) != tuple(full[3, 4])                # the scan line sits on the last revealed column
    wm = np.full((6, 10), 2, np.int32)
    assert (clip.blend(base, wm, table)[2:4, 2:8] == base[2:4, 2:8]).all()   # white matter interior is not filled
    high = np.full((6, 10), 999, np.int32)                       # an id beyond the table is clipped, not an error
    assert clip.blend(base, high, table).shape == base.shape


def test_positions_stay_inside_the_box_and_close_the_loop():
    box = ((10, 60), (20, 90), (5, 45))
    seen = np.array([clip.positions(t, 12.0, box) for t in np.linspace(0, 12, 361)])
    assert tuple(seen[0]) == tuple(seen[-1])
    for axis, (lo, hi) in enumerate(box):
        assert seen[:, axis].min() >= lo and seen[:, axis].max() < hi
        assert seen[:, axis].max() - seen[:, axis].min() > 0.5 * (hi - lo)
    assert np.abs(np.diff(seen, axis=0)).max() <= 2               # no jumps between frames
    wide = np.array([clip.positions(t, 12.0, box, inset=0.0) for t in np.linspace(0, 12, 361)])
    for axis, (lo, hi) in enumerate(box):                         # no inset: each sweep reaches both ends
        assert wide[:, axis].min() == lo and wide[:, axis].max() == hi - 1


def test_reveal_wipes_in_then_fades_out():
    assert clip.reveal(0.0, 10.0) == (0.0, 1.0)
    assert clip.reveal(2.0, 10.0)[0] == pytest.approx(0.5)
    assert clip.reveal(5.0, 10.0) == (1.0, 1.0)
    wipe, strength = clip.reveal(9.6, 10.0)
    assert wipe == 1.0 and 0 < strength < 1
    assert clip.reveal(10.0, 10.0)[1] == 0.0


@pytest.mark.parametrize("layout", sorted(clip.LAYOUTS))
@pytest.mark.parametrize("n", [1, 2, 3])
def test_pane_rects_tile_the_frame(layout, n):
    w, h = clip.LAYOUTS[layout]
    head, rects, foot = clip.pane_rects(layout, n)
    assert len(rects) == n and head[:2] == (0, 0) and foot[2:] == (w, h)
    area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in [head, *rects, foot])
    assert area == w * h
    for x0, y0, x1, y1 in rects:
        assert 0 <= x0 < x1 <= w and head[3] <= y0 < y1 <= foot[1]


def _volume():
    rng = np.random.default_rng(0)
    grey = np.zeros((24, 30, 20), np.float32)
    grey[4:20, 5:25, 3:17] = rng.uniform(50, 200, (16, 20, 14))
    labels = np.zeros(grey.shape, np.int32)
    labels[8:14, 10:18, 6:12] = 11
    table = np.zeros((20, 3), np.uint8)
    table[11] = (0, 0, 255)
    return grey, labels, table


def test_frames_shape_count_and_overlay():
    grey, labels, table = _volume()
    base = clip.grey_rgb(grey)
    assert base.shape == grey.shape + (3,) and base.dtype == np.uint8 and not base[0, 0, 0].any()
    box = clip.bounding_box(grey > 0, margin=1)
    kw = dict(layout="landscape", seconds=1.0, fps=10, title="Synthetic", credit="made-up volume")
    plain = list(clip.frames(base, (1.0, 1.0, 1.5), box, **kw))
    marked = list(clip.frames(base, (1.0, 1.0, 1.5), box, labels=labels, table=table, **kw))
    assert len(plain) == len(marked) == 10
    assert all(f.shape == (1080, 1920, 3) and f.dtype == np.uint8 for f in plain)
    assert (plain[0] == marked[0]).all()                          # nothing revealed at t = 0
    assert (plain[5] != marked[5]).any()                          # labels drawn once the wipe has passed
    two = next(clip.frames(base, (1.0, 1.0, 1.5), box, planes=("axial", "coronal"), layout="portrait", seconds=1.0, fps=10))
    assert two.shape == (1920, 1080, 3)
    alone =dict(planes=("axial",), layout="square", seconds=1.0, fps=10)     # a lone pane has no other plane to mark
    assert (next(clip.frames(base, (1.0, 1.0, 1.5), box, **alone)) == next(clip.frames(base, (1.0, 1.0, 1.5), box, crosshair=False, **alone))).all()


def test_grey_rgb_colour_map():
    grey, _, _ = _volume()
    out = clip.grey_rgb(grey, "inferno")
    assert out.shape == grey.shape + (3,) and not out[grey == 0].any()
    assert len({tuple(c) for c in out[grey > 0][:200]}) > 20      # a colour map, not one colour


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_encode_writes_a_playable_file(tmp_path):
    grey, labels, table = _volume()
    box = clip.bounding_box(grey > 0, margin=1)
    out = tmp_path / "clip.mp4"
    n = clip.encode(clip.frames(clip.grey_rgb(grey), (1.0, 1.0, 1.0), box, labels=labels, table=table, layout="square",
                                seconds=0.5, fps=10), out, layout="square", fps=10)
    assert n == 5 and out.stat().st_size > 1000
    assert out.read_bytes()[4:8] == b"ftyp"


def test_colour_fa_channels_follow_the_reorientation():
    pytest.importorskip("dipy")
    from dipy.core.gradients import gradient_table
    from dipy.core.sphere import HemiSphere, disperse_charges
    from dipy.sims.voxel import single_tensor

    rng = np.random.default_rng(1)
    theta, phi = np.pi * rng.random(30), 2 * np.pi * rng.random(30)
    dirs = disperse_charges(HemiSphere(theta=theta, phi=phi), 300)[0].vertices
    bvals, bvecs = np.r_[0, np.full(30, 1000.0)], np.r_[[[0, 0, 0]], dirs]
    gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=50)
    evals = np.array([1.7e-3, 0.3e-3, 0.3e-3])
    # a fibre along voxel axis 1 everywhere inside a block; the image is stored with voxel axes (S, R, A)
    signal = single_tensor(gtab, S0=1000, evals=evals, evecs=np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]]).T, snr=None)
    data = np.zeros((12, 12, 12, 31), np.float32)
    data[2:10, 2:10, 2:10] = signal
    affine = np.array([[0, 2, 0, 0], [0, 0, 2, 0], [2, 0, 0, 0], [0, 0, 0, 1]], float)
    rgb, mask, zooms = clip.colour_fa(data, affine, bvals, bvecs.T)
    assert rgb.shape == (12, 12, 12, 3) and zooms == (2.0, 2.0, 2.0)
    inside = rgb[mask]
    assert inside.shape[0] > 100
    assert inside[:, 0].mean() > 0.6 and inside[:, 1].mean() < 0.1 and inside[:, 2].mean() < 0.1   # voxel axis 1 is R: red
