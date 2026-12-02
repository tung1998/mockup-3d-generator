"""The hand-placed phase-1 template of docs/samples/sweatshirt.png (Codex's white long-sleeve sweatshirt,
1024x1536): a few landmarks per boundary, Coons patches between them, written as the template JSON.

    .venv/bin/python scripts/aop_sample_template.py [out.json]

F is the front body; L / R are the wearer's sleeves (L on the viewer's right). Each sleeve's first row is the F
column on its side down to the underarm, node for node (photo and pattern), so the armhole seam is shared. The
sleeves run outwards from F's side on the flat pattern (x), their length along x. Collar, cuffs and hem band are
non-printable layers drawn on top; the sleeves over F (the arms hang in front of the body's sides). Pattern units: cm."""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path("docs/samples/sweatshirt.template.json")
F_COLS, ARMHOLE_ROWS, SIDE_ROWS, SLEEVE_ROWS = 15, 7, 9, 13
W, ARMHOLE, LENGTH, SLEEVE = 56.0, 24.0, 62.0, 58.0  # body width, armhole, body length (to the hem band), sleeve

# photo px (x, y) | pattern cm (x, y), matched point for point
TOP_PHOTO = [(160, 248), (205, 222), (255, 198), (300, 178), (345, 164), (382, 200), (432, 222), (512, 232),
             (594, 222), (644, 200), (678, 164), (722, 176), (768, 196), (815, 220), (836, 246)]
TOP_PATTERN = [(0, 4), (4.5, 3), (9, 2), (13.5, 1), (18, 0), (20, 3.5), (23, 6.5), (28, 9), (33, 6.5), (36, 3.5),
               (38, 0), (42.5, 1), (47, 2), (51.5, 3), (56, 4)]
ARM_R_PHOTO = [(160, 248), (205, 330), (228, 420), (238, 500), (240, 560)]   # viewer's left: the wearer's right
ARM_L_PHOTO = [(836, 246), (795, 330), (770, 420), (752, 500), (745, 560)]
SIDE_R_PHOTO = [(240, 560), (226, 700), (218, 860), (214, 1040)]
SIDE_L_PHOTO = [(745, 560), (758, 700), (766, 860), (772, 1040)]
BOTTOM_PHOTO = [(214, 1040), (512, 1044), (772, 1040)]
# sleeves: outer edge (u = 0) and inner edge (u = 1) from the armhole to the cuff top
SLEEVE_R_OUTER = [(160, 248), (114, 290), (98, 400), (80, 500), (68, 600), (58, 700), (52, 800), (46, 900),
                  (42, 1040)]
SLEEVE_R_INNER = [(240, 560), (234, 700), (228, 860), (218, 1000), (184, 1040)]
SLEEVE_L_OUTER = [(836, 246), (884, 282), (904, 380), (922, 480), (936, 600), (946, 750), (952, 900), (956, 1040)]
SLEEVE_L_INNER = [(745, 560), (750, 700), (760, 850), (772, 1000), (836, 1040)]
CUFF_TOP_R = [(42, 1040), (184, 1040)]
CUFF_TOP_L = [(956, 1040), (836, 1040)]
SLEEVE_CUFF = 11.0  # half the cuff opening's girth seen from the front, cm (the sleeve tapers from ARMHOLE)

COLLAR = [(330, 176), (345, 164), (382, 200), (432, 222), (512, 232), (594, 222), (644, 200), (678, 164),
          (695, 176), (668, 138), (630, 118), (512, 110), (394, 118), (356, 138)]
HEM = [(210, 1028), (776, 1028), (770, 1102), (236, 1102)]
CUFF_R = [(50, 1032), (180, 1032), (170, 1110), (62, 1110)]
CUFF_L = [(840, 1032), (954, 1032), (946, 1110), (848, 1110)]

def resample(points, n: int, by=None) -> np.ndarray:
    """`n` points along the polyline, evenly by arc length (of `by`, a matched polyline, when given)."""
    p = np.asarray(points, float)
    ref = np.asarray(by if by is not None else points, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ref, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(2)], 1)


def coons(top, bottom, left, right) -> np.ndarray:
    """(rows, cols, 2) from 4 boundary curves (top / bottom: cols points left to right, left / right: rows points
    top to bottom; corners shared)."""
    top, bottom, left, right = map(np.asarray, (top, bottom, left, right))
    rows, cols = len(left), len(top)
    u = np.linspace(0, 1, cols)[None, :, None]
    v = np.linspace(0, 1, rows)[:, None, None]
    lc = (1 - v) * top[None] + v * bottom[None]
    lr = (1 - u) * left[:, None] + u * right[:, None]
    corners = ((1 - u) * (1 - v) * top[0] + u * (1 - v) * top[-1] + (1 - u) * v * bottom[0] + u * v * bottom[-1])
    return lc + lr - corners


def body():
    rows = ARMHOLE_ROWS + SIDE_ROWS - 1
    top = resample(TOP_PHOTO, F_COLS)
    top_p = resample(TOP_PATTERN, F_COLS, by=TOP_PHOTO)
    left = np.concatenate([resample(ARM_R_PHOTO, ARMHOLE_ROWS), resample(SIDE_R_PHOTO, SIDE_ROWS)[1:]])
    right = np.concatenate([resample(ARM_L_PHOTO, ARMHOLE_ROWS), resample(SIDE_L_PHOTO, SIDE_ROWS)[1:]])
    bottom = resample(BOTTOM_PHOTO, F_COLS)
    ys = np.concatenate([np.linspace(4, 4 + ARMHOLE, ARMHOLE_ROWS), np.linspace(4 + ARMHOLE, LENGTH, SIDE_ROWS)[1:]])
    left_p = np.stack([np.zeros(rows), ys], 1)
    right_p = np.stack([np.full(rows, W), ys], 1)
    bottom_p = np.stack([np.linspace(0, W, F_COLS), np.full(F_COLS, LENGTH)], 1)
    return coons(top, bottom, left, right), coons(top_p, bottom_p, left_p, right_p)


def sleeve(seam_photo, seam_pattern, outer, inner, cuff, side: int):
    """Row 0 = the F seam nodes (photo + pattern); the sleeve runs `side` (+1 right / -1 left) on the pattern."""
    cols = len(seam_photo)
    left = resample(outer, SLEEVE_ROWS)
    right = resample(inner, SLEEVE_ROWS)
    bottom = resample(cuff, cols)
    grid = coons(seam_photo, bottom, left, right)
    x0 = seam_pattern[0, 0]
    y_top = seam_pattern[:, 1]
    mid = y_top.mean()
    v = np.linspace(0, 1, SLEEVE_ROWS)[:, None]
    ys = mid + (y_top[None] - mid) * (1 - v * (1 - 2 * SLEEVE_CUFF / ARMHOLE / 2))
    xs = np.repeat(x0 + side * v * SLEEVE, cols, axis=1)
    return grid, np.stack([xs, ys], -1)


def build() -> dict:
    f_photo, f_pat = body()
    k = ARMHOLE_ROWS
    r_photo, r_pat = sleeve(f_photo[:k, 0], f_pat[:k, 0], SLEEVE_R_OUTER, SLEEVE_R_INNER, CUFF_TOP_R, -1)
    l_photo, l_pat = sleeve(f_photo[:k, -1], f_pat[:k, -1], SLEEVE_L_OUTER, SLEEVE_L_INNER, CUFF_TOP_L, +1)

    def mesh(photo, pattern):
        rows, cols = photo.shape[:2]
        return {"cols": cols, "rows": rows, "points": np.round(photo, 2).reshape(-1, 2).tolist(),
                "uv": np.round(pattern, 4).reshape(-1, 2).tolist()}

    return {
        "id": "sweatshirt-ls-front",
        "name": "Long-sleeve sweatshirt, front (Codex sample)",
        "image": "sweatshirt.png",
        "unit": "cm",
        "colorRegionMask": "auto",
        "shadingStrength": 1.6,
        "sizes": {"S": 0.94, "M": 1.0, "L": 1.06, "XL": 1.12, "2XL": 1.18},
        "layers": [
            {"piece": "F", "mesh": mesh(f_photo, f_pat)},
            {"piece": "R", "mesh": mesh(r_photo, r_pat)},  # the arms hang in front of the body's sides
            {"piece": "L", "mesh": mesh(l_photo, l_pat)},
            {"piece": "hem", "printable": False, "mask": HEM},
            {"piece": "cuffR", "printable": False, "mask": CUFF_R},
            {"piece": "cuffL", "printable": False, "mask": CUFF_L},
            {"piece": "collar", "printable": False, "mask": COLLAR},
        ],
    }


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    out.write_text(json.dumps(build(), separators=(",", ":")) + "\n")
    print(out)
