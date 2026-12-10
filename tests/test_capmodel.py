"""The cap as a solid with a few numbers (capmodel; the person: "mũ thì nó như trên khối cầu ... chỉ dùng các công
thức dịch chuyển ảnh toán học ... xoay trái phải trên dưới xyz"): the camera turns it as named, the brim bends
without stretching, the outline fit finds a pose back from the photo's masks, and the print past a piece's box is
held at its edge instead of turning back on itself."""
import cv2
import numpy as np

from fullprint import capmodel
from fullprint.layers import NAMES

# a trucker front (a V dart cut from the top) and a brim (a U notch sewn round the head), canvas px
CROWN = [[0, 2000], [100, 800], [500, 150], [850, 0], [1200, 700], [1550, 0], [1900, 150], [2300, 800], [2400, 2000]]
BRIM = [[3000, 0], [3600, 0], [3900, 300], [4200, 380], [4500, 300], [4800, 0], [5400, 0], [5300, 900],
        [4200, 1300], [3100, 900]]
SPEC = {"pieces": {"crown": {"polygon": CROWN, "box": [0, 0, 2400, 2000]},
                   "brim": {"polygon": BRIM, "box": [3000, 0, 2400, 1300]}}}
POSE = dict(capmodel.DEFAULT, yaw=12.0, pitch=8.0, roll=2.0, scale=0.25, tx=500.0, ty=520.0, a=1300.0, c=1400.0,
            square=2.6, tilt=22.0, bend=1600.0, drop=10.0, persp=0.15)


def _labels(p, shape=(1000, 1000)):
    """The photo's panel map the posed model would show: each piece's camera-facing triangles filled."""
    lab = np.zeros(shape, np.uint8)
    for k, m in capmodel._models(SPEC).items():
        pts, tris, inside = capmodel.lattice(None if k == "crown" else SPEC["pieces"][k]["polygon"], 60,
                                             closed=m if k == "crown" else None)
        xy, _ = capmodel.project(capmodel.piece_xyz(k, m, pts, p), p)
        t = tris[inside]
        t = t[capmodel.visible(xy, t, 1.0)]
        cv2.fillPoly(lab, list(xy[t].round().astype(np.int32)), NAMES.index(k) + 1)
    return lab


def test_the_camera_turns_the_cap_as_named():
    R = capmodel.rotation(20, -10, 5)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    front = np.array([[0.0, 0.0, 1000.0]])
    p = dict(POSE, yaw=30.0, pitch=0.0, roll=0.0, tx=0.0, ty=0.0, persp=0.0)
    xy, _ = capmodel.project(front, p)
    assert xy[0, 0] > 0  # yaw +: the front toward the photo's right
    xy, _ = capmodel.project(front, dict(p, yaw=0.0, pitch=20.0))
    assert xy[0, 1] > 0  # pitch +: the front tips down (photo y down)


def test_the_brim_bends_without_stretching():
    br = capmodel._models(SPEC)["brim"]
    row = np.c_[np.linspace(3200, 5200, 50), np.full(50, 800.0)]
    X = br.xyz(row, 1300.0, 25.0, 900.0)
    flat = np.hypot(*np.diff(row, axis=0).T).sum()
    bent = np.linalg.norm(np.diff(X, axis=0), axis=1).sum()
    assert abs(bent - flat) / flat < 0.01
    assert np.ptp(X[:, 1]) > 50  # it does bend: the sides fall


def test_the_crown_panel_runs_from_its_bottom_edge_to_the_button():
    cr = capmodel._models(SPEC)["crown"]
    for sq in (2.0, 4.0):
        bottom = cr.xyz(np.array([[600.0, 2000.0], [1800.0, 2000.0]]), 1300.0, 1400.0, sq)
        top = cr.xyz(np.array([[float(cr.cx[0]), cr.top]]), 1300.0, 1400.0, sq)
        assert np.allclose(bottom[:, 1], 0.0, atol=1.0)  # the whole bottom edge on the head's rim
        assert abs(top[0, 1] - 1400.0) < 5 and np.hypot(top[0, 0], top[0, 2]) < 30  # the top on the button


def test_the_outline_fit_finds_the_pose_back():
    lab = _labels(POSE)
    start = dict(POSE, yaw=POSE["yaw"] + 6, tx=POSE["tx"] + 25, scale=POSE["scale"] * 1.06, tilt=15.0)
    q = capmodel.refine(SPEC, start, lab)
    assert q["edge_cost"] < 0.3 * q["edge_cost0"]
    assert abs(q["yaw"] - POSE["yaw"]) < 2.5
    assert abs(q["tx"] - POSE["tx"]) < 8


def test_the_print_past_the_box_is_held_at_its_edge_not_turned_back():
    """cap01front: points past the crown's bottom were taken a fixed way inside the outline - the strip along the
    bottom ran back up (mirrored) and the fit step counted thousands of flipped px."""
    cr = capmodel._models(SPEC)["crown"]
    mid = np.array([[float(cr.cx[-1]), cr.bottom]])
    xy, _ = capmodel.project(cr.xyz(mid, POSE["a"], POSE["c"], POSE["square"]), POSE)
    col = np.c_[np.full(30, xy[0, 0]), xy[0, 1] + np.linspace(-60, 60, 30)]
    T = capmodel.template_at(SPEC, "crown", POSE, col, n=80)
    assert (np.diff(T[:, 1]) >= -1e-6).all()  # down the photo, down the template, never back
    assert T[:, 1].max() <= 2000 + 1e-6


def test_clean_fills_and_clips_the_parameters():
    p = capmodel.clean({"yaw": 400, "scale": 0.5})
    assert set(p) == set(capmodel.PARAMS)
    assert p["yaw"] == capmodel.BOUNDS["yaw"][1] and p["scale"] == 0.5
