import numpy as np
import pytest

from fullprint import seamgraph


def _shirt():
    """none border, F left half, L right half, collar strip on top: a vertical F/L seam at x = 20."""
    lab = np.zeros((40, 40), np.uint8)
    lab[5:35, 5:20] = 1   # F
    lab[5:35, 20:35] = 3  # L
    lab[5:8, 10:30] = 5   # collar
    return lab


def test_graph_finds_seams_and_the_outline():
    g = seamgraph.Graph(_shirt(), 1)
    d = g.describe()
    pairs = {tuple(sorted((s["left"], s["right"]))) for s in d["seams"] if not s["outline"]}
    assert ("F", "L") in pairs and ("F", "collar") in pairs and ("L", "collar") in pairs
    assert all("none" not in (s["left"], s["right"]) for s in d["seams"] if not s["outline"])
    assert any(s["outline"] for s in d["seams"]) and d["seams"][0]["outline"] is False
    fl = next(s for s in d["seams"] if {s["left"], s["right"]} == {"F", "L"})
    ends = {tuple(e) for e in fl["ends"]}
    assert (20.0, 35.0) in ends and (20.0, 8.0) in ends
    modes = {n["id"]: n["mode"] for n in d["nodes"]}
    assert modes[[n for n in d["nodes"] if n["xy"] == [20.0, 35.0]][0]["id"]] == "slide"


def test_moving_a_point_moves_the_seam_but_never_the_outline():
    lab = _shirt()
    g = seamgraph.Graph(lab, 1)
    sid = next(s["id"] for s in g.describe()["seams"] if {s["left"], s["right"]} == {"F", "L"})
    out, per = g.run([{"seam": sid, "insert": [20, 21], "to": [26, 21]}])
    assert per[0] > 0
    assert ((out > 0) == (lab > 0)).all()          # outline untouched
    assert out[21, 24] == 1 and out[21, 27] == 3     # the seam bulged into L at its middle
    assert out[9, 21] == 3 and out[34, 21] == 3      # near the ends it stays
    assert set(np.unique(out[5:8, 10:30])) == {5}    # the collar (a third piece) untouched


def test_slide_node_stays_on_the_outline():
    lab = _shirt()
    g = seamgraph.Graph(lab, 1)
    d = g.describe()
    nid = next(n["id"] for n in d["nodes"] if n["xy"] == [20.0, 35.0])
    out, _ = g.run([{"node": nid, "to": [25, 40]}])
    assert ((out > 0) == (lab > 0)).all()
    assert out[34, 23] == 1 and out[34, 26] == 3


def test_bad_ops_refuse():
    g = seamgraph.Graph(_shirt(), 1)
    with pytest.raises(seamgraph.GraphError):
        g.run([{"seam": 99, "i": 0, "to": [1, 1]}])
    with pytest.raises(seamgraph.GraphError):
        g.run([{"bogus": 1}])


def test_outline_moves_only_next_to_the_dragged_point():
    lab = np.zeros((60, 60), np.uint8)
    lab[10:50, 10:50] = 1
    lab[30:32, 10:12] = 0          # a small notch far from the drag: must stay exact
    g = seamgraph.Graph(lab, 3)
    sid = next(s["id"] for s in g.describe()["seams"] if s["outline"] and s["length_px"] > 100)
    out, per = g.run([{"seam": sid, "insert": [30, 50], "to": [30, 54]}])
    assert per[0] > 0
    assert out[52, 30] == 1                       # the bottom edge bulged out at x 30
    assert (out[30:32, 10:12] == 0).all()         # the notch kept
    diff = np.argwhere(out != lab)
    assert diff[:, 0].min() >= 45                 # nothing changed away from the drag


def test_deleting_a_point_straightens_that_span():
    lab = np.zeros((60, 60), np.uint8)
    lab[10:50, 10:50] = 1
    lab[10:50, 30:50] = 3
    lab[25:35, 30:34] = 1          # a bump on the F/L seam
    g = seamgraph.Graph(lab, 3)
    s = next(s for s in g.describe()["seams"] if not s["outline"] and {s["left"], s["right"]} == {"F", "L"})
    i = min(range(len(s["points"])), key=lambda k: abs(s["points"][k][0] - 34) + abs(s["points"][k][1] - 25))
    out, per = g.run([{"seam": s["id"], "delete": i}])
    assert per[0] > 0


def test_chain_pts_denser_where_it_bends():
    straight = [[x, 0] for x in range(200)]
    t = np.linspace(0, np.pi, 200)
    arc = [[round(60 * np.cos(a)), round(60 * np.sin(a))] for a in t]
    assert len(seamgraph.chain_pts(arc, 1)) > len(seamgraph.chain_pts(straight, 1))
    assert len(seamgraph.chain_pts(arc, 3)) > len(seamgraph.chain_pts(arc, 0))


def _stairs():
    """F above none along a ragged diagonal: steps of 1, 3, 1, 3 ... rows (a staircase with uneven teeth)."""
    lab = np.zeros((80, 80), np.uint8)
    x = 10
    for y in range(10, 70):
        lab[y, 5:x] = 1
        x += 1 if (y // 2) % 2 else 0
    lab[5:10, 5:40] = 1
    return lab


def test_smooth_turns_ragged_steps_into_an_even_line_and_clears_a_speck():
    lab = _stairs()
    lab[40, 60] = 1                                  # a lone speck outside
    g = seamgraph.Graph(lab, 1)
    out, per = g.run([{"smooth": "all"}])
    assert out[40, 60] == 0
    widths = [(out[y] > 0).sum() for y in range(15, 65)]
    steps = np.diff(widths)
    assert set(np.unique(steps)) <= {0, 1}           # still a staircase (pixels), but never back / two at once
    assert ((out > 0) != (lab > 0)).sum() < 100      # it follows the line, it does not move it


def test_corner_point_makes_straight_spans():
    lab = _shirt()
    g = seamgraph.Graph(lab, 1)
    sid = next(s["id"] for s in g.describe()["seams"] if {s["left"], s["right"]} == {"F", "L"})
    g.run([{"seam": sid, "insert": [20, 21], "to": [26, 21]}])
    i = next(k for k, p in enumerate(g.describe()["seams"][sid]["points"]) if p == [26.0, 21.0])
    curved = g.lab.copy()
    out, _ = g.run([{"seam": sid, "corner": i}])
    assert g.describe()["seams"][sid]["corners"] == [i]
    # a straight line from (20, 8) to (26, 21): px (23, 14) centre 23.5 lies left of x = 20 + 6 * 6.5 / 13 = 23.0
    assert out[14, 23] == 3
    assert (out != curved).sum() > 0
