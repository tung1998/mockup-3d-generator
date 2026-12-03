import numpy as np

from fullprint import tour


def _lab():
    lab = np.zeros((300, 400), np.int32)
    lab[50:250, 80:320] = 1
    lab[50:250, 80:140] = 4
    return lab


def test_tour_boxes_cover_every_border_px():
    lab = _lab()
    for what in ("outline", "seams", "all"):
        e = tour.border_px(lab, what)
        boxes = tour.tour_boxes(lab, what, 64)
        cov = np.zeros(lab.shape, bool)
        for x0, y0, x1, y1 in boxes:
            cov[y0:y1, x0:x1] = True
        assert (e & ~cov).sum() == 0, what
    assert len(tour.tour_boxes(lab, "seams", 64)) <= 6  # one 200 px seam: a handful of tiles, not one per px


def test_sheet_numbers_tiles():
    lab = _lab()
    base = np.full((300, 400, 3), 200, np.uint8)
    img = tour.sheet(base, lab, tour.tour_boxes(lab, "seams", 64)[:3], 3.0)
    assert img.width > 0 and img.height > 0


