"""What the project's agents said they were missing on the 2026-12-07 refine round (30 mockups), as tools:
- they could not see the Codex stitch lines off_seam judges against (aop_view seams);
- grid_check said ok where scores failed, and gave no place for bunched nodes (verdict, bunched_at);
- labels_undo past a labels_apply left the newer build mark, so the next apply moved the hand edit (undo + BUILT);
- jagged flagged the 1-2 px every three-region corner has (junction_zone);
- they ended runs with "do you want me to change the code?" instead of a list we can work from (agent_feedback)."""
import numpy as np
import pytest
from PIL import Image

from fullprint import checks, feedback, pixels, seamlines


def _two_pieces(h=60, w=60):
    lab = np.zeros((h, w), np.int32)
    lab[5:55, 5:30] = 1
    lab[5:55, 30:55] = 3
    return lab


def test_judged_lines_are_the_ones_off_seam_uses():
    lab = _two_pieces()
    lines = np.zeros(lab.shape, np.uint8)
    lines[10:50, 36] = 255  # a traced line 6 px right of the 30|31 border
    mid = seamlines.judged_lines(lab, lines)
    assert mid[20:40, 36].all() and not mid[:, :33].any()
    off = seamlines.off_lines(lab, lines)
    assert off[20:40, 29:31].any()  # the border is flagged against that very line


def test_view_draws_the_judged_line():
    lab = _two_pieces()
    base = np.full(lab.shape + (3,), 128, np.uint8)
    lines = np.zeros(lab.shape, bool)
    lines[10:50, 36] = True
    mid = seamlines.judged_lines(lab, lines.astype(np.uint8) * 255)
    img, info = pixels.view(base, lab, [30, 20, 42, 32], 10, outline=False, grid=False, seams=(lines, mid))
    a = np.asarray(img)
    R = pixels.RULER
    centre = a[R + 5 * 10 + 5, R + 6 * 10 + 5]  # px (36, 25)
    assert tuple(centre) == pixels.SEAM_JUDGED
    assert info["seam_lines"]["judged_px_here"] >= 10


def test_bunched_nodes_are_located():
    cols, rows = 4, 3
    G = np.stack(np.meshgrid(np.arange(cols + 1) * 10.0, np.arange(rows + 1) * 10.0), -1)
    G[2, 3] = G[2, 2] + 0.1  # node c3 r2 sits on c2 r2
    at = checks.bunched_at(G.reshape(-1, 2).tolist(), cols, rows)
    assert {(b["c"], b["r"]) for b in at} == {(2, 2), (3, 2)}
    assert checks.bunched_nodes(G.reshape(-1, 2).tolist(), cols, rows) == 2


def test_score_grid_verdict_and_small_flips_not_listed():
    c = {"coverage": 1.0, "seam_to_edge_px": {"median": 1, "p90": 2}, "sides": {}, "bunched": 0,
         "print": {"piece_px": 100_000, "flip_px": 6, "tear_px": 0, "squeezed_px": 0, "stretched_px": 0}}
    v = checks.score_grid(c)
    assert v["ok"] and not any("lật" in i for i in v["issues"])
    c["print"]["flip_px"] = 400
    v = checks.score_grid(c)
    assert not v["ok"] and any("lật" in i for i in v["issues"])


def test_junction_zone_spares_three_region_corners():
    lab = _two_pieces()
    z = pixels.junction_zone(lab)
    assert z[5, 30] and z[54, 30]  # where 1, 3 and none meet
    assert not z[30, 30]  # along the plain 1|3 border
    assert not z[30, 5]  # along the plain outline


def test_undo_puts_back_the_build_mark(tmp_path):
    a = np.zeros((10, 10), np.uint8)
    b = a.copy()
    b[2:5, 2:5] = 1
    Image.fromarray(a).save(tmp_path / "labels.png")
    Image.fromarray(a).save(tmp_path / pixels.BUILT)
    pixels.save_labels(tmp_path, b, "hand edit")  # history keeps a + build mark a
    Image.fromarray(b * 2).save(tmp_path / pixels.BUILT)  # a later build
    pixels.undo(tmp_path)
    assert (np.asarray(Image.open(tmp_path / pixels.BUILT)) == a).all()
    assert (np.asarray(Image.open(tmp_path / "labels.png")) == a).all()


def test_feedback_rows_merge_votes(tmp_path):
    r1 = feedback.add(tmp_path, "tool", "aop_view cannot show seamlines.png, the line off_seam measures against",
                      template="t1")
    r2 = feedback.add(tmp_path, "tool", "aop_view cannot show seamlines.png which off_seam measures against",
                      template="t2")
    assert r2.get("merged") and r2["id"] == r1["id"] and r2["votes"] == 2
    feedback.add(tmp_path, "check", "jagged flags the corner where cuff, sleeve and body meet", template="t3")
    rows = feedback.listing(tmp_path)["rows"]
    assert rows[0]["id"] == r1["id"] and len(rows) == 2
    feedback.update(tmp_path, r1["id"], "done", "aop_view seams=true")
    assert [r["kind"] for r in feedback.listing(tmp_path)["rows"]] == ["check"]
    with pytest.raises(feedback.FeedbackError):
        feedback.add(tmp_path, "nope", "something long enough to pass")


def _ribbed_hem(groove_y=40, border_y=40):
    """A white top piece over a rib hem: vertical rib texture, one dark horizontal stitch groove at groove_y."""
    h, w = 80, 120
    photo = np.full((h, w, 3), 225, np.uint8)
    photo[:, ::3] = 205  # vertical ribs across the seam
    photo[groove_y - 1:groove_y + 1, :] = 150  # the stitch groove
    lab = np.zeros((h, w), np.int32)
    lab[5:75, 5:115] = 1
    lab[border_y:75, 5:115] = 7  # hem below the border
    return photo, lab


def test_seat_moves_a_trace_onto_the_groove_and_off_seam_spares_the_border_there():
    photo, lab = _ribbed_hem(40, 40)
    lines = np.zeros(lab.shape, np.uint8)
    lines[45:47, 15:105] = 255  # Codex drew its line 5-6 px below the groove
    seated = seamlines.seat(lines, photo)
    ys = np.nonzero(seated[:, 60])[0]
    assert ys.min() >= 38 and ys.max() <= 42
    assert seamlines.off_lines(lab, lines)[30:50, 30:90].any()  # judged on the trace alone: flagged
    assert not seamlines.off_lines(lab, lines, photo=photo)[30:50, 30:90].any()  # on the real groove: fine


def test_border_off_both_the_trace_and_the_groove_stays_flagged():
    photo, lab = _ribbed_hem(40, 51)  # border 11 px inside the rib, as gen0021's hem was
    lines = np.zeros(lab.shape, np.uint8)
    lines[45:47, 15:105] = 255
    assert seamlines.off_lines(lab, lines, photo=photo)[45:55, 30:90].any()


def test_backdrop_coloured_px_are_not_cloth_left_out():
    h, w = 60, 60
    photo = np.full((h, w, 3), (90, 140, 200), np.uint8)  # blue wall
    photo[:, 30:] = 235  # white cloth
    lab = np.zeros((h, w), np.int32)
    lab[:, 30:] = 1
    bd = pixels.backdrop_like(lab, photo)
    assert bd[30, 25] and not bd[30, 35]
    photo[:, 27:30] = 235  # a 3 px strip of cloth left out: cloth-coloured, still judged
    assert not pixels.backdrop_like(lab, photo)[30, 28]
