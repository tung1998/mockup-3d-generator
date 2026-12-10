import numpy as np

from fullprint import seamlines


def _tee():
    lab = np.zeros((100, 120), np.int32)
    lab[10:90, 10:110] = 1  # F
    lab[10:90, 10:40] = 4  # R: seam drawn at x 40
    photo = np.full((100, 120, 3), 235, np.uint8)
    return lab, photo


def test_twin_rows_guide_peaks_between_them():
    lab, _ = _tee()
    lines = np.zeros(lab.shape, np.uint8)
    lines[:, 45] = lines[:, 51] = 255  # twin stitch rows, seam at x 48
    gd = seamlines.guide(lines, lab)
    assert abs(int(np.argmax(gd[50])) - 48) <= 1


def test_seam_follows_the_traced_line_and_off_seam_clears():
    lab, photo = _tee()
    lines = np.zeros(lab.shape, np.uint8)
    lines[:, 46] = 255  # the stitches are 6 px into F
    assert seamlines.off_lines(lab, lines).sum() > 0
    out = seamlines.snap_all(lab, photo, lines)
    cols = [np.flatnonzero(out[y] == 4).max() for y in range(25, 75)]
    assert all(44 <= c <= 47 for c in cols), cols
    assert seamlines.off_lines(out, lines).sum() == 0


def test_pocket_topstitching_is_no_seam():
    # a patch pocket's border is its folded edge; the stitches traced 8 px inside it are its topstitching
    from fullprint.layers import NAMES
    lab, _ = _tee()
    pocket = NAMES.index("pocket") + 1
    lab[50:85, 50:100] = pocket
    lines = np.zeros(lab.shape, np.uint8)
    lines[58, 58:92] = lines[58:80, 58] = lines[58:80, 92] = 255  # 8 px inside the pocket's edge
    assert seamlines.off_lines(lab, lines).sum() == 0
    lines[:, 46] = 255  # a real seam drawn off is still judged
    assert seamlines.off_lines(lab, lines).sum() > 0


def test_outline_lines_are_not_seams():
    lab, _ = _tee()
    lines = np.zeros(lab.shape, np.uint8)
    lines[10, :] = 255  # the garment's top edge traced
    assert seamlines.guide(lines, lab).max() == 0


def test_red_put_back_into_the_photo_frame():
    rng = np.random.default_rng(0)
    photo = (rng.random((80, 80, 3)) * 255).astype(np.uint8)
    photo = np.repeat(np.repeat(photo[::8, ::8], 8, 0), 8, 1)  # texture the flow can follow
    model = np.roll(photo, 2, axis=1).copy()  # the model's picture moved 2 px right
    model[:, 42:45] = (255, 0, 0)  # its line at x 42-44 = x 40-42 in the photo
    m, moved = seamlines.align_back(model, photo)
    xs = np.flatnonzero(m[40])
    assert len(xs) and abs(xs.mean() - 41) <= 1.5, xs
