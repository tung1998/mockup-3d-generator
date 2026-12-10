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


def test_drag_moves_only_the_piece_border_inside_the_area():
    import numpy as np
    from fullprint import pixels
    from fullprint.layers import NAMES
    lab = np.zeros((100, 100), np.uint8)
    F = NAMES.index("F") + 1
    lab[:, :50] = F  # border at x = 50
    out = pixels.drag(lab, "F", (50, 50), (60, 50), radius=20)
    assert (out[50, 50:60] == F).all()  # pushed out 10 px at the drag point
    assert (out[10, :] == lab[10, :]).all() and (out[90, :] == lab[90, :]).all()  # outside the area: untouched
    row = [int((out[y] == F).sum()) for y in (50, 40, 34)]
    assert row[0] > row[1] > row[2] >= 50  # fading towards the rim
    import pytest
    with pytest.raises(pixels.PixelError):
        pixels.drag(lab, "F", (50, 50), (64, 50), radius=20)  # too long for the area


def test_refine_seam_moves_the_piece_border_onto_the_stitch_line():
    import numpy as np
    from fullprint import pixels
    h, w = 80, 80
    photo = np.full((h, w, 3), 230, np.uint8)
    photo[:, 44:46] = 120  # the stitch line, 12 px right of the painted border
    lab = np.zeros((h, w), np.uint8)
    lab[:, :32] = pixels.label_value("F")
    lab[:, 32:] = pixels.label_value("L")
    out = pixels.refine_seam(lab, photo, [0, 0, w, h], "F", "L", band=18, smooth=6)
    cols = [int((out[y] == pixels.label_value("F")).sum()) for y in range(25, 55)]
    assert all(40 <= c <= 48 for c in cols), cols
    assert set(np.unique(out)) <= {pixels.label_value("F"), pixels.label_value("L")}


def test_smooth_seams_removes_steps_but_keeps_the_outline():
    lab = np.zeros((80, 80), np.int32)
    lab[10:70, 10:70] = 1
    lab[10:70, 40:70] = 2
    for y in range(10, 70, 6):  # 3 px steps and teeth along the F/B seam
        lab[y:y + 3, 37:40] = 2
        lab[y + 3:y + 4, 40:43] = 1
    assert pixels.ragged_seams(lab).sum() > 50
    out = pixels.smooth_seams(lab)
    assert ((out > 0) == (lab > 0)).all()  # the garment outline is untouched
    assert pixels.ragged_seams(out).sum() < 10
    cols = [np.flatnonzero(out[y, 10:70] == 2)[0] + 10 for y in range(20, 60)]
    assert max(cols) - min(cols) <= 1  # one straight seam


def test_smooth_seams_keeps_a_thin_strip():
    lab = np.zeros((60, 60), np.int32)
    lab[5:55, 5:55] = 1
    lab[5:55, 29:33] = 5  # a 4 px collar-like strip
    out = pixels.smooth_seams(lab)
    assert (out == 5).sum() >= 0.75 * (lab == 5).sum()


def test_smooth_outline_fills_notches_and_keeps_the_shape():
    lab = np.zeros((80, 80), np.int32)
    lab[10:70, 10:60] = 1
    for y in range(14, 66, 5):  # 2 px notches and teeth along the right edge
        lab[y:y + 2, 58:60] = 0
        lab[y + 2:y + 3, 60:62] = 1
    out = pixels.smooth_outline(lab)
    assert pixels.ragged_outline(out).sum() < pixels.ragged_outline(lab).sum() / 3
    assert abs(int((out > 0).sum()) - 60 * 50) < 120  # same size
    assert out[40, 30] == 1 and out[40, 70] == 0


def test_snap_outline_moves_the_outline_onto_the_colour_change():
    photo = np.zeros((60, 60, 3), np.uint8)
    photo[:] = (205, 157, 111)  # skin
    photo[:, :30] = (235, 235, 235)  # white cloth up to x 30
    photo[:, 14:28] = (150, 138, 130)  # in shade towards the side
    photo[:, 28:30] = (110, 80, 60)  # its dark contour line
    lab = np.zeros((60, 60), np.int32)
    lab[:, :27] = 1  # the map stops 3 px short, before the contour
    lab[20:30, 27:33] = 1  # and spills 3 px onto skin here
    out = pixels.snap_outline(lab, photo)
    rows = [np.flatnonzero(out[y] > 0).max() for y in range(5, 55)]
    assert all(28 <= r <= 29 for r in rows), rows


def test_wall_strip_labelled_garment_is_peeled_and_not_regrown():
    # a beige wall strip (bright, saturated) between the white cloth and a dark door frame: the outside mean is
    # dragged dark, so the colour rule alone keeps the strip; the wall rule peels it
    photo = np.zeros((80, 80, 3), np.uint8)
    photo[:] = (90, 50, 30)  # dark frame
    photo[:, :46] = (170, 120, 82)  # beige wall strip x 40-45
    photo[:, :40] = (225, 222, 220)  # white cloth up to x 40
    photo[:, 36:40] = (150, 138, 130)  # cloth in shade
    lab = np.zeros((80, 80), np.int32)
    lab[:, :44] = 1  # the map takes 4 px of wall
    assert pixels.tinted_edge(lab, photo).sum() > 0
    out = pixels.snap_outline(lab, photo)
    rows = [np.flatnonzero(out[y] > 0).max() for y in range(10, 70)]
    assert all(38 <= r <= 40 for r in rows), rows
    assert pixels.tinted_edge(out, photo).sum() == 0


def _gap_scene():
    # a grey wall (205), a white arm (L, x 10-40) and body (F, x 52-100) with the wall seen between them (x 40-52)
    # down to y 90 where the gap opens; the map gives the gap to F. A grey patch on the arm's own outer edge
    # (x 10-18, y 30-50, the far side in shade) is cloth.
    photo = np.full((120, 120, 3), 205, np.uint8)
    photo[0:90, 10:40] = 232
    photo[0:90, 52:100] = 236
    photo[30:50, 10:18] = 205
    lab = np.zeros((120, 120), np.int32)
    lab[0:90, 10:40] = pixels.label_value("L")
    lab[0:80, 40:100] = pixels.label_value("F")  # the gap down to y 80 taken by F; y 80-90 already none
    lab[80:90, 52:100] = pixels.label_value("F")
    return photo, lab


def test_wall_gap_between_arm_and_body_is_peeled():
    photo, lab = _gap_scene()
    gap = pixels.wall_gaps(lab, photo)
    assert gap[10:80, 42:50].mean() > 0.9  # the wall between arm and body
    assert not gap[30:50, 10:18].any()  # the arm's own shaded edge stays
    assert not gap[:, 52:].any() and not gap[:, :40].any()
    out = pixels.snap_outline(lab, photo)
    assert (out[10:80, 42:50] == 0).mean() > 0.9
    assert (out[30:50, 12:18] > 0).all()


def test_wall_gap_is_not_counted_as_cloth_left_out():
    photo, lab = _gap_scene()
    lab[0:80, 40:52] = 0  # the map right: the gap is none
    zone = pixels.wall_gap_zone(lab, photo)
    assert zone[10:80, 42:50].all()
    assert not pixels.wall_gaps(lab, photo).any()


def _dark_wall_scene():
    # a charcoal backdrop (48), a white sleeve (L, x 30-60) with a 2 px dark contour line on its outer edge (x 30-32),
    # the map giving L a 20 px strip of backdrop outside it (x 10-30) - round 20 (gen0020): ~24k px of dark wall in
    # the pieces, no split check flagged it (wall_in / wall_gaps only knew a light / saturated wall)
    rng = np.random.default_rng(0)
    photo = np.clip(48 + rng.normal(0, 2, (120, 120, 1)), 0, 255).repeat(3, -1).astype(np.uint8)
    photo[10:110, 30:60] = 236
    photo[10:110, 30:32] = 70
    lab = np.zeros((120, 120), np.int32)
    lab[10:110, 10:60] = pixels.label_value("L")
    return photo, lab


def test_dark_wall_taken_into_a_piece_is_flagged_and_peeled():
    photo, lab = _dark_wall_scene()
    cut = pixels.dark_wall_in(lab, photo)
    assert cut[14:106, 12:28].mean() > 0.9  # the backdrop strip
    assert not cut[:, 33:].any()  # the cloth stays
    maps = pixels.defect_maps(photo, lab, (lab > 0).astype(np.float32))
    assert maps["wall_in"][14:106, 12:28].mean() > 0.9
    out = pixels.harness(lab, photo)
    assert (out[14:106, 12:28] == 0).mean() > 0.9 and (out[14:106, 34:58] > 0).all()


def test_dark_wall_check_leaves_a_clean_map_and_a_light_wall_alone():
    photo, lab = _dark_wall_scene()
    lab[:, 10:30] = 0  # the map right: the sleeve's own dark contour line (2 px) is no wall strip
    assert not pixels.dark_wall_in(lab, photo).any()
    photo2, lab2 = _gap_scene()  # a light grey wall: not this check's
    assert not pixels.dark_wall_in(lab2, photo2).any()


def test_off_edge_leaves_a_seam_centred_in_its_groove_to_off_seam():
    # two white pieces sewn at y 50: a 5 px groove (dark middle, grey flanks); the border at its middle is right
    photo = np.full((100, 100, 3), 120, np.uint8)
    photo[10:90, 10:90] = 235
    photo[48:53, 10:90] = 200
    photo[50, 10:90] = 150
    lab = np.zeros((100, 100), np.int32)
    lab[10:50, 10:90] = pixels.label_value("F")
    lab[50:90, 10:90] = pixels.label_value("hem")
    garment = (lab > 0).astype(np.float32)
    lines = np.zeros((100, 100), bool)
    lines[50, 10:90] = True
    seam = np.zeros((100, 100), bool)
    seam[49, 15:85] = True
    without = pixels.defect_maps(photo, lab, garment)["off_edge"]
    with_lines = pixels.defect_maps(photo, lab, garment, lines=lines)["off_edge"]
    assert not (with_lines & seam).any()
    assert with_lines.sum() <= without.sum()


def test_wall_rule_leaves_a_coloured_garment_alone():
    photo = np.zeros((80, 80, 3), np.uint8)
    photo[:] = (230, 230, 230)
    photo[:, :40] = (200, 40, 40)  # red cloth
    lab = np.zeros((80, 80), np.int32)
    lab[:, :40] = 1
    assert pixels.tinted_edge(lab, photo).sum() == 0


def test_shaded_side_next_to_skin_is_cloth():
    # the body's side turning away beside an arm: grey, dark (V 60-120), barely tinted, then saturated skin
    photo = np.zeros((80, 80, 3), np.uint8)
    photo[:] = (150, 100, 70)  # skin, S ~136
    photo[:, :40] = (230, 230, 230)  # lit white cloth
    for i, x in enumerate(range(32, 40)):  # its shaded side, darkening
        v = 125 - 8 * i
        photo[:, x] = (v, v - 8, v - 14)
    lab = np.zeros((80, 80), np.int32)
    lab[:, :32] = 1  # the map stops where the cloth gets dark
    out = pixels.snap_outline(lab, photo)
    rows = [np.flatnonzero(out[y] > 0).max() for y in range(10, 70)]
    assert all(r >= 37 for r in rows), rows
    # a 1 px blended rim next to skin is not a strip left out
    lab2 = np.zeros((80, 80), np.int32)
    lab2[:, :39] = 1
    assert pixels.cloth_left_out(lab2, photo).sum() == 0


def test_marks_and_border_tour(built):
    app, c, d = built
    m = c.post("/templates/auto/marks", json={"box": [120, 40, 80, 90], "note": "lệch"}).json()
    assert m["box"] == [80, 40, 120, 90] and not m["done"]
    assert len(c.get("/templates/auto/marks").json()) == 1
    svc = app.state.aop
    png, info = svc.marks_view("auto")
    assert png[:4] == b"\x89PNG" and len(info["marks"]) == 1
    svc.mark_update("auto", m["id"], done=True, reply="đã sửa")
    assert svc.marks("auto", open_only=True) == []
    png, info = svc.border_tour("auto", "all")
    assert png[:4] == b"\x89PNG" and info["tiles"] >= 1 and info["pages"] >= 1
    assert c.post(f"/templates/auto/marks/{m['id']}", json={"delete": True}).json() == {"deleted": m["id"]}


def test_marks_inspect_white_even_when_image_copy_is_truncated(built):
    app, c, d = built
    # The post-normalize photo is white.png; an interrupted image.png copy must not block looking at marks.
    Image.open(d / "image.png").save(d / "white.png")
    (d / "image.png").write_bytes((d / "image.png").read_bytes()[:100])
    m = c.post("/templates/auto/marks", json={"box": [80, 40, 120, 90], "note": "check white"}).json()
    png, info = app.state.aop.marks_view("auto", defects=False)
    assert png[:4] == b"\x89PNG" and info["marks"][0]["id"] == m["id"]


def test_fill_nicks_closes_notches_spikes_and_slits():
    from fullprint import pixels as P
    lab = np.zeros((40, 40), np.int32)
    lab[5:35, 5:20] = 1
    lab[5:35, 20:35] = 4
    lab[12, 20:22] = 1            # 2 px tooth of piece 1 into piece 4
    lab[20:22, 5] = 0             # 2 px notch into the outline
    lab[5, 10] = 0
    lab[4, 25] = 4                # 1 px spike out of the outline
    lab[3:15, 19:22] = 0          # a 3 px slit of background between the two pieces
    lab[3:5, :] = 0
    lab[4, 25] = 4
    assert P.nicks(lab).any()
    out = P.fill_nicks(lab)
    assert not P.nicks(out).any()
    assert (out[5:15, 19:22] > 0).all()          # slit closed
    assert out[20, 5] == 1 and out[4, 25] == 0   # notch filled, spike gone
    assert (P.fill_nicks(out) == out).all()      # no drift
    # a smooth diagonal staircase and a wide gap are left alone
    clean = np.zeros((40, 40), np.int32)
    for y in range(40):
        clean[y, : 5 + y // 2] = 1
        clean[y, 5 + y // 2 + 6:] = 3
    assert not P.nicks(clean).any()
    assert (P.fill_nicks(clean) == clean).all()


def test_band_tip_rim_joins_collar_but_not_a_crossing_chain():
    from fullprint import pixels as P
    h, w = 60, 80
    photo = np.full((h, w, 3), (200, 150, 110), np.uint8)       # skin, saturated
    lab = np.zeros((h, w), np.int32)
    col = P.label_value("collar")
    for y in range(30, 60):                                     # a collar band ending in a point at the top
        x0 = 10 + (60 - y) // 2
        lab[y, x0:x0 + 8] = col
    ys, xs = np.nonzero(lab == col)
    photo[ys, xs] = (235, 235, 235)
    for i in range(14):                                         # its rim running on past the tip, 2 px thick
        photo[29 - i // 2:31 - i // 2, 27 + i] = (232, 232, 232)
    for y in range(35, 55):                                     # a chain crossing the band's inner edge
        photo[y, 30:32] = (225, 225, 225)
    rim = P.band_tip_rims(lab, photo)
    assert rim[22:31, 27:41].sum() >= 10
    assert not rim[35:55, 30:32].any()
