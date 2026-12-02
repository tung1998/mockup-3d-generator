"""The pixel harness (fullprint/pixels.py): look at the panel map px by px, find, change exactly, undo, apply."""
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fullprint import pixels
from fullprint.layers import NAMES, PALETTE
from fullprint.server import create_app
from tests.test_aop_auto import Painter
from tests.test_aop_editing import data_url, photo

F, R = NAMES.index("F") + 1, NAMES.index("R") + 1


@pytest.fixture()
def built(tmp_path):
    app = create_app(tmp_path / "aop")
    with TestClient(app, base_url="http://127.0.0.1:8090") as c:
        c.post("/templates", json={"imageUrl": data_url(photo()), "id": "auto"})
        job = app.state.aop.auto_job("auto", client=Painter())
        assert c.get(f"/jobs/{job['id']}", params={"wait": 60}).json()["status"] == "done"
        yield app, c, tmp_path / "aop" / "templates" / "auto"


def labels(d):
    return np.asarray(Image.open(d / "labels.png"), np.int32)


def test_view_is_px_exact_with_a_ruler(built):
    app, c, d = built
    r = c.post("/templates/auto/pixels/view", json={"box": [190, 90, 210, 110], "scale": 10})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    info = json.loads(r.headers["X-View-Info"])
    assert info["box"] == [190, 90, 210, 110] and info["scale"] == 10 and info["size"] == [200, 200]
    img = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
    assert img.shape == (200 + pixels.RULER, 200 + pixels.RULER, 3)
    lab = labels(d)
    edge_x = next(x for x in range(190, 210) if lab[100, x] == F and lab[100, x + 1] == 0)  # the body's right edge
    X = pixels.RULER + (edge_x + 1 - 190) * 10
    Y = pixels.RULER + (100 - 90) * 10 + 5
    assert tuple(img[Y, X]) == (255, 255, 255)  # the garment / wall border drawn on that pixel edge
    for base in ("white", "garment", "checker", "paint"):
        assert c.post("/templates/auto/pixels/view", json={"base": base, "box": [0, 0, 60, 60]}).status_code == 200
    assert c.post("/templates/auto/pixels/view", json={"base": "nope"}).status_code == 422


def test_pixel_info_and_issues(built):
    app, c, d = built
    pts = c.post("/templates/auto/pixels/info", json={"points": [[150, 100], [10, 10], [140, 167], [999, 0]]}).json()
    p = pts["points"]
    assert p[0]["piece"] == "F" and p[1]["piece"] == "none" and p[2]["skin"] and p[3]["error"]
    found = c.get("/templates/auto/pixels/issues").json()["issues"]
    assert isinstance(found, list)
    for f in found:
        assert len(f["box"]) == 4 and f["kinds"]


def test_exact_edits_undo_and_apply(built):
    app, c, d = built
    before = labels(d)
    # one pixel of wall -> body, a body block -> none only where it is body, a polygon by px centres
    ops = [{"piece": "F", "pixels": [[230, 120]]},
           {"piece": "none", "rect": [140, 60, 150, 64], "only": ["F"]},
           {"piece": "R", "polygon": [[10, 200], [14, 200], [14, 204], [10, 204]]}]
    r = c.post("/templates/auto/labels/edit", json={"ops": ops}).json()
    after = labels(d)
    assert after[120, 230] == F and before[120, 230] == 0
    assert (after[60:64, 140:150] == 0).all()
    poly = np.argwhere(after[195:210, 5:20] == R) + (195, 5)
    assert poly.min(0).tolist() == [200, 10] and poly.max(0).tolist() == [203, 13]  # centres inside: 4x4 px
    assert r["changed_px"] == int((after != before).sum()) and r["applied"] is False
    # fill: the whole 4-connected none-region round (230, 120)'s neighbour stays, the island goes back to wall
    c.post("/templates/auto/labels/edit", json={"ops": [{"piece": "none", "fill": [230, 120]}]})
    assert labels(d)[120, 230] == 0
    assert c.post("/templates/auto/labels/undo").json()["left"] >= 1
    assert labels(d)[120, 230] == F
    c.post("/templates/auto/labels/undo")
    assert (labels(d) == before).all()
    bad = c.post("/templates/auto/labels/edit", json={"ops": [{"piece": "sleeve", "rect": [0, 0, 1, 1]}]})
    assert bad.status_code == 422
    # apply: the pieces follow the map
    c.post("/templates/auto/labels/edit", json={"ops": [{"piece": "none", "rect": [150, 60, 160, 70], "only": ["F"]}]})
    res = c.post("/templates/auto/labels/apply", json={}).json()
    assert "F" in res["pieces"]["added"]
    m = np.asarray(Image.open(d / "mask-F.png"))
    assert m[65, 155] == 0 and m[100, 150] == 255


def test_refine_snap_grabcut_and_repaint(built):
    app, c, d = built
    lab = labels(d)
    # push the body's right border 4 px into the wall, then let the photo pull it back
    c.post("/templates/auto/labels/edit", json={"ops": [{"piece": "F", "rect": [200, 60, 204, 200], "only": ["none"]}]})
    assert (labels(d)[100, 200:204] == F).all()
    r = c.post("/templates/auto/labels/refine", json={"box": [180, 50, 230, 210], "method": "snap"}).json()
    assert r["changed_px"] > 0
    assert (labels(d)[100, 202:204] == 0).all()
    r = c.post("/templates/auto/labels/refine", json={"box": [180, 50, 230, 210], "method": "grabcut", "piece": "F"})
    assert r.status_code == 200
    assert c.post("/templates/auto/labels/refine", json={"box": [0, 0, 5, 5], "method": "grabcut"}).status_code == 422

    class Tile:
        usage = []

        def edit_image(self, image, prompt, **kw):  # paints the whole crop as body
            assert "ZOOMED-IN CROP" in prompt and max(image.size) >= 1000
            return Image.new("RGB", image.size, PALETTE["F"][3])
    out, info = pixels.refine_repaint(Tile(), lab, np.asarray(photo()), [120, 80, 140, 100])
    assert (out[85:95, 125:135] == F).all() and info["zoom"] > 1
    assert (out[:80] == lab[:80]).all()  # nothing outside the box


def test_repaint_borders_moves_seams_onto_the_photo():
    """A seam 4 px off: zoomed tiles along it are repainted (the fake model paints by the photo's colour, and names
    the panels the other way round, as a crop can) and the seam lands where the photo has it; outline untouched."""
    h, w = 240, 300
    lab = np.zeros((h, w), np.int32)
    lab[20:220, 30:270] = F
    lab[20:220, 150:270] = R
    photo_a = np.zeros((h, w, 3), np.uint8)
    photo_a[:, :154] = (200, 40, 40)
    photo_a[:, 154:] = (40, 40, 200)
    photo_a[:20] = photo_a[220:] = (255, 255, 255)

    class Swapped:
        usage = []
        calls = 0

        def edit_image(self, image, prompt, **kw):
            assert "ZOOMED-IN CROP" in prompt and max(image.size) >= 1000
            Swapped.calls += 1
            a = np.asarray(image.convert("RGB")).astype(int)
            out = np.empty(a.shape, np.uint8)
            out[:] = PALETTE["F"][3]
            out[a[..., 0] > a[..., 2] + 50] = PALETTE["R"][3]  # red cloth painted as R: the names swapped
            out[a.min(-1) > 230] = (0, 0, 0)
            return Image.fromarray(out)

    boxes = pixels.border_tiles(lab, tile=96, max_tiles=10)
    assert boxes and all(b[0] <= 150 <= b[2] for b in boxes)  # only along the panel seam, not the outline
    out, info = pixels.repaint_borders(Swapped(), lab, photo_a, tile=96, max_tiles=10, band=6, min_shift=0)
    assert info["calls"] == Swapped.calls == len(boxes)
    assert (out[60:180, 151:154] == F).all() and (out[60:180, 156:160] == R).all()
    assert ((out > 0) == (lab > 0)).all()  # the garment outline is never touched
    assert (out[:, :140] == lab[:, :140]).all()  # far from the seam: as it was
    # by default a 4 px move is taken for the model's own wobble: dropped
    tiles = pixels.repaint_tiles(Swapped(), lab, photo_a, tile=96, max_tiles=10)
    assert 3 < pixels.tile_shift(lab[tiles[0][0][1]:tiles[0][0][3], tiles[0][0][0]:tiles[0][0][2]], tiles[0][1]) < 6
    assert (pixels.merge_tiles(lab, tiles, band=6, min_shift=6) == lab).all()
    assert (pixels.merge_tiles(lab, tiles, band=6, min_shift=3)[60:180, 151:154] == F).all()


def test_mcp_lists_the_harness():
    from fullprint.mcp_tools import TOOLS
    for t in ("aop_view", "aop_pixels", "aop_issues", "labels_edit", "labels_refine", "labels_undo", "labels_apply"):
        assert t in TOOLS


def test_match_and_grow_ops(built):
    app, c, d = built
    before = labels(d)
    # grow the body 2 px into the wall on its right edge only (box), smooth
    r = c.post("/templates/auto/labels/edit",
               json={"ops": [{"piece": "F", "grow": 2, "box": [195, 60, 215, 200], "only": ["none"]}]}).json()
    after = labels(d)
    edge = max(x for x in range(240) if before[100, x] == F)
    assert after[100, edge + 2] == F and after[100, edge + 3] == 0 and r["changed_px"] > 0
    assert (after[:, :195] == before[:, :195]).all()  # nothing outside the box
    # shrink it back: what it loses goes to none
    c.post("/templates/auto/labels/edit", json={"ops": [{"piece": "F", "grow": -2, "box": [195, 60, 215, 200]}]})
    assert labels(d)[100, edge + 1] == 0
    c.post("/templates/auto/labels/undo")
    c.post("/templates/auto/labels/undo")
    assert (labels(d) == before).all()
    # magic wand on the photo: the backdrop's colour inside a box -> none, only where it was body
    bg = np.asarray(photo())[10, 10].tolist()
    c.post("/templates/auto/labels/edit", json={"ops": [{"piece": "F", "rect": [205, 100, 215, 110]}]})
    r = c.post("/templates/auto/labels/edit", json={"ops": [
        {"piece": "none", "box": [200, 95, 220, 115], "match": {"base": "photo", "rgb": bg, "tol": 10}, "only": ["F"]}]})
    assert r.status_code == 200 and (labels(d)[100:110, 205:215] == 0).all()
    bad = c.post("/templates/auto/labels/edit", json={"ops": [{"piece": "F", "match": {"rgb": [0, 0, 0]}}]})
    assert bad.status_code == 422


def test_fit_seams_smooths_a_staircase_seam():
    from fullprint.layers import fit_seams
    lab = np.zeros((120, 120), np.int32)
    lab[10:110, 10:110] = 1
    for y in range(10, 110):  # body | sleeve seam at x 60 with a 2 px zig-zag
        lab[y, 60 + (2 if (y // 4) % 2 else 0):110] = 3
    out = fit_seams(lab, np.full((120, 120, 3), 128, np.uint8))
    assert ((out > 0) == (lab > 0)).all()  # the garment is not changed
    xs = [int(np.argmax(out[y, 10:] == 3)) + 10 for y in range(30, 90)]
    assert max(xs) - min(xs) <= 1  # the zig-zag is gone


def test_vote_maps_lands_midway_and_renames():
    from fullprint.layers import vote_maps
    a = np.zeros((40, 80), np.int32)
    a[5:35, 5:75] = 1
    a[5:35, 40:75] = 3
    b = a.copy()
    b[5:35, 5:75] = 1
    b[5:35, 44:75] = 4  # the other paint: seam 4 px right, sleeve named the other way
    out = vote_maps([a, b])
    assert set(np.unique(out)) == {0, 1, 3}
    assert int(np.argmax(out[20] == 3)) in (41, 42, 43)
    c = b.copy()
    c[5:35, 20:44] = 4  # a wide disagreement (24 px): not a shift, the first map stays
    out_c = vote_maps([a, c], max_gap=8)
    assert (out_c[20, 21:39] == 1).all()


def test_merge_crops_takes_the_finer_borders():
    from fullprint.layers import crop_boxes, merge_crops
    full = np.zeros((40, 80), np.int32)
    full[5:35, 5:75] = 1
    full[5:35, 40:75] = 3
    boxes = crop_boxes(40, 80)
    assert len(boxes) == 4 and boxes[0][:2] == (0, 0) and boxes[3][2:] == (80, 40)
    crops = []
    for (x0, y0, x1, y1) in boxes:  # each crop painted at 2x, seam 4 px (2 px at 1x) right, sleeve renamed 4
        hi = np.zeros((2 * (y1 - y0), 2 * (x1 - x0)), np.int32)
        ys, xs = np.mgrid[y0:y1:0.5, x0:x1:0.5]
        hi[(ys >= 5) & (ys < 35) & (xs >= 5) & (xs < 75)] = 1
        hi[(ys >= 5) & (ys < 35) & (xs >= 42) & (xs < 75)] = 4
        crops.append(((x0, y0, x1, y1), hi))
    out = merge_crops(full, crops)
    assert set(np.unique(out)) == {0, 1, 3}
    assert int(np.argmax(out[20] == 3)) in (41, 42, 43)
