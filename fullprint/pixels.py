"""The pixel harness: look at a template's panel map down to the single pixel, find what looks wrong, and change it
exactly. Built for an agent (MCP tools in mcp_tools.py, REST in api.py), usable by a script.

The panel map is `labels.png` of the template (0 = not garment, 1 + index in layers.NAMES), the one the automatic
build and the pixel editor write. Edits change it in place (each one saved to labels_history/ first, so
`undo` steps back); `apply` rebuilds the pieces, meshes, seams and light from it (no AI call).

Coordinates are photo pixels: x right, y down, a pixel (x, y) covers [x, x+1) x [y, y+1). A box is
[x0, y0, x1, y1], x1 / y1 exclusive."""
import io
import os
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fullprint import quality
from fullprint.layers import NAMES, PALETTE, PAINT_PROMPT, _fill_unknown, classify, snap_labels
from fullprint.segment import skin

WHITE_SKIN_SAT = 100  # HSV saturation (0-255): skin on the white image ~120-150, cloth lit warm by the arm ~55-90

HISTORY = 30          # edits kept for undo
VIEW_MAX = 1100       # px of a view's longer side (the ruler not counted)
RULER = 30            # px of the ruler bands
PIECE_OF = {n: i + 1 for i, n in enumerate(NAMES)}


class PixelError(ValueError):
    pass


# --- the map --------------------------------------------------------------------------------------------------------------
def load_labels(d: Path, size: tuple[int, int]) -> np.ndarray:
    f = d / "labels.png"
    if not f.is_file():
        raise PixelError("this template has no panel map yet (labels.png): build it first (template_auto)")
    lab = np.asarray(Image.open(f).convert("L"), np.int32)
    if lab.shape != (size[1], size[0]):
        raise PixelError(f"labels.png is {lab.shape[1]}x{lab.shape[0]}, the photo {size[0]}x{size[1]}")
    return lab


def save_labels(d: Path, lab: np.ndarray, note: str) -> int:
    """Keep the current map in the history, then write the new one. Returns the history depth."""
    hist = d / "labels_history"
    hist.mkdir(exist_ok=True)
    cur = d / "labels.png"
    if cur.is_file():
        stamp = f"{time.time():.3f}"
        (hist / f"{stamp}.png").write_bytes(cur.read_bytes())
        (hist / f"{stamp}.json").write_text(json.dumps({"note": note[:200]}))
    files = sorted(hist.glob("*.png"))
    for f in files[:-HISTORY]:
        f.unlink(missing_ok=True)
        f.with_suffix(".json").unlink(missing_ok=True)
    Image.fromarray(np.clip(lab, 0, 255).astype(np.uint8)).save(cur)
    return len(files[-HISTORY:])


def undo(d: Path) -> dict:
    hist = d / "labels_history"
    files = sorted(hist.glob("*.png")) if hist.is_dir() else []
    if not files:
        raise PixelError("nothing to undo")
    last = files[-1]
    note = json.loads(last.with_suffix(".json").read_text()).get("note") if last.with_suffix(".json").is_file() else ""
    (d / "labels.png").write_bytes(last.read_bytes())
    last.unlink()
    last.with_suffix(".json").unlink(missing_ok=True)
    return {"undone": note, "left": len(files) - 1}


def label_value(name) -> int:
    if name in (None, "none", "background", 0, "0"):
        return 0
    if isinstance(name, int) and 0 <= name <= len(NAMES):
        return name
    base = str(name).rstrip("LR0123456789") if str(name) not in PIECE_OF else str(name)
    if base not in PIECE_OF:
        raise PixelError(f"piece: one of {['none'] + NAMES} (cuffL / cuffR = cuff)")
    return PIECE_OF[base]


def box_of(box, w: int, h: int, pad: int = 0) -> tuple[int, int, int, int]:
    if box is None:
        return 0, 0, w, h
    if len(box) != 4:
        raise PixelError("box: [x0, y0, x1, y1] photo px")
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    x0, y0, x1, y1 = max(0, min(x0, x1) - pad), max(0, min(y0, y1) - pad), min(w, max(x0, x1) + pad), min(h, max(y0, y1) + pad)
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise PixelError("the box is empty or outside the photo")
    return x0, y0, x1, y1


# --- looking ----------------------------------------------------------------------------------------------------------------
def _font(size: int):
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def colours(lab: np.ndarray) -> np.ndarray:
    pal = np.zeros((len(NAMES) + 1, 3), np.uint8)
    for i, n in enumerate(NAMES):
        pal[i + 1] = PALETTE[n][3]
    return pal[np.clip(lab, 0, len(NAMES))]


def borders(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(px whose right neighbour differs, px whose lower neighbour differs)."""
    right = np.zeros(lab.shape, bool)
    down = np.zeros(lab.shape, bool)
    right[:, :-1] = lab[:, :-1] != lab[:, 1:]
    down[:-1] = lab[:-1] != lab[1:]
    return right, down


def view(base: np.ndarray, lab: np.ndarray, box, scale: float | None = None, fill: float = 0.0,
         outline: bool = True, grid: bool | None = None, marks: list | None = None,
         defects: dict | None = None) -> tuple[Image.Image, dict]:
    """A zoomed look at `box` of `base` (RGB, photo size): each photo px a scale x scale block (nearest), the panel
    borders drawn ON the pixel edges in their panel's colour (white where garment meets not-garment), the label
    colours filled at `fill` opacity, a pixel grid from 8x, a ruler of photo coordinates on top and left. `marks`:
    [{box, text?}] drawn as numbered yellow frames."""
    h, w = lab.shape
    x0, y0, x1, y1 = box_of(box, w, h)
    bw, bh = x1 - x0, y1 - y0
    if scale is None:
        scale = VIEW_MAX / max(bw, bh)
        scale = float(int(scale)) if scale >= 1 else scale
    scale = max(0.05, min(float(scale), 40.0))
    W, H = max(1, int(round(bw * scale))), max(1, int(round(bh * scale)))
    if W * H > 4_000_000:
        raise PixelError("that view would be too large: a smaller box or scale")
    crop = base[y0:y1, x0:x1]
    if fill > 0:
        c = colours(lab[y0:y1, x0:x1]).astype(np.float32)
        a = (lab[y0:y1, x0:x1] > 0)[..., None] * float(fill)
        crop = (crop * (1 - a) + c * a).astype(np.uint8)
    if defects:  # the px each check counts, painted half over the photo (the later kinds on top)
        crop = crop.astype(np.float32)
        for name, m in defects.items():
            sel = m[y0:y1, x0:x1]
            crop[sel] = crop[sel] * 0.35 + np.array(DEFECT_COLOURS[name], np.float32) * 0.65
        crop = crop.astype(np.uint8)
    img = cv2.resize(crop, (W, H), interpolation=cv2.INTER_NEAREST if scale >= 1 else cv2.INTER_AREA)
    if grid if grid is not None else scale >= 8:
        g = (img.astype(np.int16) * 0.8).astype(np.uint8)
        for x in range(0, bw + 1):
            X = int(round(x * scale))
            if X < W:
                img[:, X] = g[:, X]
        for y in range(0, bh + 1):
            Y = int(round(y * scale))
            if Y < H:
                img[Y, :] = g[Y, :]
    if outline:
        sub = lab[y0:y1, x0:x1]
        right, down = borders(sub)
        col = colours(sub)
        if scale >= 2:  # lines on the pixel edges, coloured as the panel on their left / top
            t = max(1, int(scale // 6))
            for (ys, xs) in (np.nonzero(right),):
                for y, x in zip(ys, xs):
                    c = (255, 255, 255) if (sub[y, x] == 0 or sub[y, x + 1] == 0) else tuple(int(v) for v in col[y, x])
                    X = int(round((x + 1) * scale))
                    cv2.line(img, (X, int(round(y * scale))), (X, int(round((y + 1) * scale)) - 1), c, t)
            for (ys, xs) in (np.nonzero(down),):
                for y, x in zip(ys, xs):
                    c = (255, 255, 255) if (sub[y, x] == 0 or sub[y + 1, x] == 0) else tuple(int(v) for v in col[y, x])
                    Y = int(round((y + 1) * scale))
                    cv2.line(img, (int(round(x * scale)), Y), (int(round((x + 1) * scale)) - 1, Y), c, t)
        else:
            edge = cv2.resize((right | down).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            img[edge] = (255, 255, 255)
    out = Image.new("RGB", (W + RULER, H + RULER), (245, 245, 245))
    out.paste(Image.fromarray(img), (RULER, RULER))
    d = ImageDraw.Draw(out)
    f = _font(11)
    step = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000) if s * scale >= 46)
    for x in range((x0 // step) * step, x1 + 1, step):
        if x < x0:
            continue
        X = RULER + int(round((x - x0) * scale))
        d.line([(X, RULER - 6), (X, RULER)], fill=(0, 0, 0))
        d.text((X + 2, 4), str(x), fill=(0, 0, 0), font=f)
    for y in range((y0 // step) * step, y1 + 1, step):
        if y < y0:
            continue
        Y = RULER + int(round((y - y0) * scale))
        d.line([(RULER - 6, Y), (RULER, Y)], fill=(0, 0, 0))
        d.text((1, Y + 1), str(y), fill=(0, 0, 0), font=f)
    for i, m in enumerate(marks or []):
        bx = box_of(m["box"], w, h)
        r = [RULER + (bx[0] - x0) * scale, RULER + (bx[1] - y0) * scale, RULER + (bx[2] - x0) * scale,
             RULER + (bx[3] - y0) * scale]
        d.rectangle(r, outline=(255, 220, 0), width=2)
        d.text((r[0] + 3, r[1] + 2), str(m.get("text", i + 1)), fill=(255, 220, 0), font=_font(14))
    present = sorted({int(v) for v in np.unique(lab[y0:y1, x0:x1])})
    legend = {("none" if v == 0 else NAMES[v - 1]): list(PALETTE[NAMES[v - 1]][3]) if v else [0, 0, 0] for v in present}
    extra = {"defect_colours": {k: list(DEFECT_COLOURS[k]) for k in defects},
             "defect_px_here": {k: int(m[y0:y1, x0:x1].sum()) for k, m in defects.items()}} if defects else {}
    return out, {**extra, "box": [x0, y0, x1, y1], "scale": round(scale, 3), "size": [W, H], "ruler_px": RULER,
                 "image_px_to_photo": f"photo_x = {x0} + (image_x - {RULER}) / {round(scale, 3)}; same for y with {y0}",
                 "panels_here": legend}


def pixel_info(photo: np.ndarray, white: np.ndarray | None, lab: np.ndarray, garment: np.ndarray, points) -> list[dict]:
    h, w = lab.shape
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    mag = np.sqrt(sum(cv2.Sobel(gray[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(gray[..., c], cv2.CV_32F, 0, 1) ** 2
                      for c in range(3)))
    out = []
    for p in points[:200]:
        x, y = int(p[0]), int(p[1])
        if not (0 <= x < w and 0 <= y < h):
            out.append({"x": x, "y": y, "error": "outside the photo"})
            continue
        v = int(lab[y, x])
        nb = sorted({int(lab[yy, xx]) for yy in range(max(0, y - 1), min(h, y + 2)) for xx in range(max(0, x - 1), min(w, x + 2))})
        out.append({"x": x, "y": y, "piece": "none" if v == 0 else NAMES[v - 1], "photo_rgb": photo[y, x].tolist(),
                    "white_rgb": white[y, x].tolist() if white is not None else None,
                    "garment_alpha": round(float(garment[y, x]), 3), "skin": bool(skin(photo[y:y + 1, x:x + 1])[0, 0]),
                    "edge_strength": round(float(mag[y, x]), 1),
                    "neighbours": ["none" if n == 0 else NAMES[n - 1] for n in nb]})
    return out


# --- finding ----------------------------------------------------------------------------------------------------------------
DEFECT_COLOURS = {"fringe": (255, 0, 0), "uncovered": (255, 220, 0), "bleed": (0, 230, 255), "jagged": (255, 0, 255),
                  "ragged": (160, 0, 255), "cloth_out": (0, 120, 255), "wall_in": (200, 110, 40), "island": (255, 255, 255), "nick": (255, 90, 200), "wavy": (255, 0, 160),
                  "uneven": (120, 255, 200), "off_seam": (0, 160, 90),
                  "off_edge": (255, 140, 0), "skin_in": (0, 255, 0)}


def defect_maps(photo: np.ndarray, lab: np.ndarray, garment: np.ndarray,
                white: np.ndarray | None = None, lines: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The px of each defect kind (see issues)."""
    h, w = lab.shape
    _, defects = quality.measure_template(photo, lab, garment)
    maps = {k_: defects[k_] for k_ in ("fringe", "uncovered", "bleed") if k_ in defects}
    # those compare each px with the mean colour round it (a dark door frame drags the wall's mean away): on the
    # white garment photo a bright saturated px next to neutral cloth is wall / skin, never cloth left out
    wall = wall_px(lab, photo)
    for k_ in ("fringe", "uncovered"):
        if k_ in maps:
            maps[k_] = maps[k_] & ~wall
    if "bleed" in maps:  # the garment's grey shaded side is cloth, not skin / wall coloured over
        maps["bleed"] = maps["bleed"] & ~cloth_like(lab, photo)
    jag = np.zeros((h, w), bool)
    for v in np.unique(lab):
        m = (lab == v).astype(np.float32)
        if m.sum() < 50:
            continue
        sm = cv2.GaussianBlur(m, (0, 0), 1.5) > 0.5
        jag |= sm ^ (m > 0.5)
    maps["jagged"] = jag
    maps["ragged"] = ragged_seams(lab) | _clusters(ragged_outline(lab))
    maps["cloth_out"] = cloth_left_out(lab, photo)
    maps["wall_in"] = tinted_edge(lab, photo)
    maps["island"] = islands(lab)
    maps["nick"] = nicks(lab)
    # a band's rim curving on past its tip (band_tip_rims) is a 2-3 px line by nature: not a nick / ragged edge
    rim = band_rim_zone(lab, photo)
    if rim.any():
        for k_ in ("nick", "ragged", "jagged"):
            maps[k_] = maps[k_] & ~rim
    maps["wavy"] = wavy_seams(lab)
    maps["uneven"] = uneven_bands(lab)
    if lines is not None:  # the stitches the image model traced (seamlines.png)
        from fullprint.seamlines import off_lines
        maps["off_seam"] = off_lines(lab, lines)
    g = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    mag = np.sqrt(sum(cv2.Sobel(g[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g[..., c], cv2.CV_32F, 0, 1) ** 2
                      for c in range(3)))
    right, down = borders(lab)
    border = right | down
    if border.any():
        strong = mag > np.percentile(mag[border], 75)
        dist = cv2.distanceTransform((~strong).astype(np.uint8), cv2.DIST_L2, 3)
        maps["off_edge"] = border & (dist > 2) & (dist <= 8)
    sk = skin(photo)
    # skin only where every version agrees: a white tee in warm light passes the rule on the photo, its whitened
    # copy in a warm shadow passes too - the original grey / coloured cloth does not (`white` may be a list)
    for other in (white if isinstance(white, (list, tuple)) else [white]):
        if other is not None:
            # on the white garment image the cloth in a warm shadow is a pale, barely tinted tone (HSV S ~20-55),
            # skin stays saturated (S ~120+): skin there must be saturated too
            # and lit: the cloth's dark warm shadow line next to an arm is saturated too, but dark (V ~110-130)
            hsv_o = cv2.cvtColor(other, cv2.COLOR_RGB2HSV)
            sk &= skin(other) & (hsv_o[..., 1] > WHITE_SKIN_SAT) & (hsv_o[..., 2] > CLOTH_VAL + 10)
    maps["skin_in"] = (lab > 0) & sk & (cv2.erode((lab > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    # a thin occluder cut out of a piece (a necklace): its edges are not outline faults, the geometry bridges it
    gap = bridge_labels(lab) != lab
    if gap.any():
        zone = cv2.dilate(gap.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        for k_ in maps:
            maps[k_] = maps[k_] & ~zone
    return maps


def issues(photo: np.ndarray, lab: np.ndarray, garment: np.ndarray, k: int = 12, half: int = 48,
           white: np.ndarray | None = None, lines: np.ndarray | None = None) -> list[dict]:
    """Where the map looks wrong, worst first: [{box, kinds: {kind: px}, score}]. Kinds:
    fringe / uncovered / bleed (fullprint/steps/edges: cloth left out, wall or skin coloured over), jagged (any border
    off its own smoothed line: staircases and spurs, panel borders included), ragged (a piece/piece seam off its smoothed line at seam scale,
    steps of 3-10 px, or clustered teeth / notches on the outline: smooth_borders fixes it), off_edge (a border with no edge in the
    photo under it but a strong one within 2-8 px: misplaced), skin_in (skin px labelled garment)."""
    h, w = lab.shape
    maps = defect_maps(photo, lab, garment, white, lines)
    weight = {"fringe": 2, "uncovered": 2, "bleed": 2, "jagged": 1, "ragged": 1.5, "cloth_out": 2, "wall_in": 2, "island": 2, "nick": 2, "wavy": 1.5, "uneven": 1.5, "off_seam": 1.5, "off_edge": 1.5, "skin_in": 2}
    acc = np.zeros((h, w), np.float32)
    for k_, m in maps.items():
        acc += m.astype(np.float32) * weight[k_]
    score = cv2.boxFilter(acc, -1, (2 * half, 2 * half), normalize=False)
    out = []
    for _ in range(k):
        y, x = (int(v) for v in np.unravel_index(int(np.argmax(score)), score.shape))
        if score[y, x] < 12:
            break
        bx = [max(0, x - half), max(0, y - half), min(w, x + half), min(h, y + half)]
        kinds = {k_: int(m[bx[1]:bx[3], bx[0]:bx[2]].sum()) for k_, m in maps.items()}
        out.append({"box": bx, "score": round(float(score[y, x]), 1), "kinds": {k_: v for k_, v in kinds.items() if v}})
        score[max(0, y - 2 * half):y + 2 * half, max(0, x - 2 * half):x + 2 * half] = 0
    return out


# --- changing ---------------------------------------------------------------------------------------------------------------
def centres_inside(pts: np.ndarray, w: int, h: int) -> np.ndarray:
    """uint8 mask of the px whose centre (x + 0.5, y + 0.5) is inside the polygon (even-odd rule): exact, no
    anti-aliasing and no boundary px drawn as a line would be."""
    m = np.zeros((h, w), np.uint8)
    x0, y0 = max(0, int(np.floor(pts[:, 0].min()))), max(0, int(np.floor(pts[:, 1].min())))
    x1, y1 = min(w, int(np.ceil(pts[:, 0].max())) + 1), min(h, int(np.ceil(pts[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return m
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64) + 0.5
    inside = np.zeros(xx.shape, bool)
    n = len(pts)
    for i in range(n):
        (xa, ya), (xb, yb) = pts[i], pts[(i + 1) % n]
        if ya == yb:
            continue
        cross = ((ya > yy) != (yb > yy)) & (xx < (xb - xa) * (yy - ya) / (yb - ya) + xa)
        inside ^= cross
    m[y0:y1, x0:x1] = inside
    return m


def drag(lab: np.ndarray, piece: str, src, dst, radius: float, only: list | None = None) -> np.ndarray:
    """Drag one piece's border like a finger (the editor's push tool): the px within `radius` of `src` (the drag
    area) move by dst - src, fully at `src` and fading to nothing at the area's rim; only px where `piece` is on one
    side change (its border moves, the neighbour gives or takes), `only` limits what it may overwrite."""
    h, w = lab.shape
    v = label_value(piece)
    sx, sy = (float(a) for a in src)
    dx, dy = float(dst[0]) - sx, float(dst[1]) - sy
    r = float(radius)
    if r < 2:
        raise PixelError("radius: the drag area, >= 2 px")
    if np.hypot(dx, dy) > 0.6 * r:
        raise PixelError(f"the drag ({np.hypot(dx, dy):.0f} px) must stay under 0.6 x radius ({0.6 * r:.0f}): "
                         "a bigger area, or several shorter drags")
    x0, x1 = int(max(0, sx - r - 1)), int(min(w, sx + r + 2))
    y0, y1 = int(max(0, sy - r - 1)), int(min(h, sy + r + 2))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    def fall(x, y):  # 1 at src, 0 at the rim
        return np.clip(1 - ((x - sx) ** 2 + (y - sy) ** 2) / (r * r), 0, 1) ** 2
    # a source px s goes to s + v * fall(s): each px p takes the label of the s that lands on it (solved by a few
    # fixed-point rounds), so the border point at `src` lands exactly on `dst`
    ux, uy = xx.copy(), yy.copy()
    for _ in range(12):
        q = fall(ux, uy)
        ux, uy = xx - dx * q, yy - dy * q
    q = np.maximum(fall(xx, yy), fall(ux, uy))
    fx = np.clip(np.rint(ux), 0, w - 1).astype(int)
    fy = np.clip(np.rint(uy), 0, h - 1).astype(int)
    old = lab[y0:y1, x0:x1]
    new = lab[fy, fx]
    ch = (new != old) & ((new == v) | (old == v)) & (q > 0)
    if only is not None:
        ok = np.isin(old, [label_value(o) for o in only]) | (old == v)
        ch &= ok
    out = lab.copy()
    out[y0:y1, x0:x1][ch] = new[ch]
    return out


def edit(lab: np.ndarray, ops: list[dict], bases: dict | None = None) -> tuple[np.ndarray, list[dict]]:
    """Exact px edits, in order. Each op: {piece: name | "none", one of rect: [x0,y0,x1,y1] | polygon: [[x,y]...] |
    circle: [x, y, r] | line: [[x,y]...] (+ width px, default 1) | pixels: [[x,y]...] | fill: [x, y] (the
    4-connected region of that px's label) | grow: n px (the piece grown, n < 0 shrunk into `to`, within box) | match: {base: photo | white, rgb, tol} or {base, white_below: mean
    level} (+ connected_to [x, y]) within `box`, only?: [labels it may change, e.g. ["none"]], box?: a clip box}.
    A polygon covers the px whose centre is inside it (no anti-aliasing)."""
    h, w = lab.shape
    out = lab.copy()
    report = []
    for i, op in enumerate(ops):
        if not isinstance(op, dict):
            raise PixelError(f"op {i}: an object")
        v = label_value(op.get("piece", "none"))
        m = np.zeros((h, w), np.uint8)
        if "rect" in op:
            x0, y0, x1, y1 = box_of(op["rect"], w, h)
            m[y0:y1, x0:x1] = 1
        elif "polygon" in op:
            pts = np.asarray(op["polygon"], np.float64)
            if pts.ndim != 2 or len(pts) < 3:
                raise PixelError(f"op {i}: polygon needs 3+ [x, y] points")
            m = centres_inside(pts, w, h)
        elif "circle" in op:
            cx, cy, r = (float(t) for t in op["circle"])
            yy, xx = np.mgrid[0:h, 0:w]
            m[((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2) <= r * r] = 1
        elif "line" in op:
            pts = np.asarray(op["line"], np.float64)
            if pts.ndim != 2 or len(pts) < 2:
                raise PixelError(f"op {i}: line needs 2+ points")
            cv2.polylines(m, [np.round(pts).astype(np.int32)], False, 1, max(1, int(op.get("width", 1))), cv2.LINE_8)
        elif "pixels" in op:
            for p in op["pixels"][:100000]:
                x, y = int(p[0]), int(p[1])
                if 0 <= x < w and 0 <= y < h:
                    m[y, x] = 1
        elif "match" in op:  # a magic wand: px of `box` whose colour is near rgb (or, with `white_below`, whose
            # colour in the white photo is darker than that: cloth the image model whitened vs what it left as it was)
            mt = op["match"]
            if "box" not in op:
                raise PixelError(f"op {i}: match needs a box")
            src = (bases or {}).get(mt.get("base", "photo"))
            if src is None:
                raise PixelError(f"op {i}: match base: one of {sorted(bases or {})}")
            x0, y0, x1, y1 = box_of(op["box"], w, h)
            sub = src[y0:y1, x0:x1].astype(np.float32)
            if "white_below" in mt:
                sel_sub = sub.mean(-1) < float(mt["white_below"])
            else:
                rgb = np.asarray(mt.get("rgb"), np.float32)
                if rgb.shape != (3,):
                    raise PixelError(f"op {i}: match.rgb [r, g, b] or match.white_below")
                sel_sub = np.linalg.norm(sub - rgb, axis=-1) <= float(mt.get("tol", 20))
            m[y0:y1, x0:x1] = sel_sub
            if mt.get("connected_to"):  # only the parts touching that px
                cx, cy = (int(v) for v in mt["connected_to"])
                n, cc = cv2.connectedComponents(m, connectivity=4)
                m = (cc == cc[cy, cx]).astype(np.uint8) if m[cy, cx] else np.zeros_like(m)
        elif "grow" in op:  # the piece itself grown (n > 0) or shrunk (n < 0) by |n| px (a disc), inside `box`
            n_px = int(op["grow"])
            if "box" not in op or n_px == 0:
                raise PixelError(f"op {i}: grow needs a box and n != 0 (px; negative shrinks)")
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(n_px) + 1,) * 2)
            cur = (out == v).astype(np.uint8)
            if n_px > 0:
                m = ((cv2.dilate(cur, k) > 0) & (cur == 0)).astype(np.uint8)
            else:  # what it loses goes to `to` (default none)
                m = ((cur > 0) & (cv2.erode(cur, k) == 0)).astype(np.uint8)
                v = label_value(op.get("to", "none"))
        elif "fill" in op:
            x, y = (int(t) for t in op["fill"])
            if not (0 <= x < w and 0 <= y < h):
                raise PixelError(f"op {i}: fill point outside the photo")
            region = (out == out[y, x]).astype(np.uint8)
            n, cc = cv2.connectedComponents(region, connectivity=4)
            m = (cc == cc[y, x]).astype(np.uint8)
        else:
            raise PixelError(f"op {i}: give rect, polygon, circle, line, pixels or fill")
        sel = m > 0
        if "box" in op:
            x0, y0, x1, y1 = box_of(op["box"], w, h)
            clip = np.zeros((h, w), bool)
            clip[y0:y1, x0:x1] = True
            sel &= clip
        if op.get("only"):
            allowed = [label_value(a) for a in op["only"]]
            sel &= np.isin(out, allowed)
        changed = int((out[sel] != v).sum())
        out[sel] = v
        report.append({"op": i, "piece": "none" if v == 0 else NAMES[v - 1], "changed_px": changed})
    return out, report


def refine_snap(lab: np.ndarray, photo: np.ndarray, box, radii=(6, 3)) -> np.ndarray:
    """The borders inside `box` moved onto the photo's edges (layers.snap_labels), the rest untouched."""
    h, w = lab.shape
    x0, y0, x1, y1 = box_of(box, w, h)
    pad = max(radii) * 3
    X0, Y0, X1, Y1 = box_of([x0, y0, x1, y1], w, h, pad)
    # eps 1e-4: the white garment on a light backdrop is a faint edge (a contrast of ~15 L), 1e-3 smoothed it away
    sub = snap_labels(lab[Y0:Y1, X0:X1], photo[Y0:Y1, X0:X1], tuple(int(r) for r in radii), eps=1e-4)
    out = lab.copy()
    out[y0:y1, x0:x1] = sub[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    return out


def refine_seam(lab: np.ndarray, photo: np.ndarray, box, piece, other=None, band: int = 20, smooth: float = 12.0,
                near: float = 0.3, grow: bool = False, flatten: float = 0.0,
                guide: np.ndarray | None = None) -> np.ndarray:
    """Inside `box`, the border between `piece` and `other` (default: every other piece; never the garment's outline)
    moved onto the stitch line: each border px looks along its normal +-band px for the darkest thin line of the
    photo (its fine detail, a seam's groove), a little pulled to stay near (`near`); the offsets are smoothed along
    the border (Gaussian `smooth` px, weighted by how clear the line was), then the strip relabelled between the
    two pieces only. For a seam the image model drew 5-25 px off its stitches; snap only moves 3-12 px onto colour
    edges and a seam between two white panels has none. `grow`: the border only moves into `other` (`piece`
    grows) - for a collar, whose inner neck shadow is darker than its seam and would pull the border inwards.
    `flatten` > 0: no photo - the border moved onto its own course smoothed along it (Gaussian `flatten` px of
    arc): waves and wobbles go, the line stays where it runs (wavy_seams finds them). `guide` (full frame, from
    seamlines.guide: the stitches the image model traced) replaces the photo's grooves: the border follows the middle
    of the traced seam where one runs within band, stays where none does."""
    h, w = lab.shape
    v = label_value(piece)
    x0, y0, x1, y1 = box_of(box, w, h)
    X0, Y0, X1, Y1 = box_of([x0, y0, x1, y1], w, h, 2 * band + 8)
    sub = lab[Y0:Y1, X0:X1]
    A = sub == v
    B = (sub > 0) & ~A if other is None else sub == label_value(other)
    if A.sum() < 20 or B.sum() < 20:
        raise PixelError(f"{piece} or its neighbour is (almost) absent in the box")
    k3 = np.ones((3, 3), np.uint8)
    P = A & (cv2.dilate(B.astype(np.uint8), k3) > 0)  # A's px on the A / B border
    if P.sum() < 5:
        raise PixelError(f"{piece} does not meet the other piece in the box")
    dinA = cv2.distanceTransform(A.astype(np.uint8), cv2.DIST_L2, 5)
    doutA = cv2.distanceTransform((~A).astype(np.uint8), cv2.DIST_L2, 5)
    sdf = np.where(A, dinA, -doutA).astype(np.float32)
    ss = cv2.GaussianBlur(sdf, (0, 0), 3)
    gy, gx = np.gradient(ss)
    nrm = np.hypot(gx, gy) + 1e-6
    nx, ny = -gx / nrm, -gy / nrm  # A -> B
    gray = cv2.cvtColor(photo[Y0:Y1, X0:X1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    groove = cv2.GaussianBlur(cv2.GaussianBlur(gray, (0, 0), 4) - gray, (0, 0), 1.0)  # dark thin lines > 0
    if guide is not None:
        groove = guide[Y0:Y1, X0:X1].astype(np.float32)
    # the border as ordered runs (the contour of A where B is next to it): one smooth offset per run by dynamic
    # programming - each point looks along its normal for the groove, a jump between neighbours costs, so the path
    # follows one continuous line (a fold or a necklace crossing it is not taken)
    ks = np.arange(0 if grow else -band, band + 0.5, 1.0, dtype=np.float32)
    spread = 0.25 if guide is not None else float(np.std(groove)) + 1e-6
    cnts, _ = cv2.findContours(A.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    kP = np.zeros(sub.shape, np.float32)
    have = np.zeros(sub.shape, bool)
    for c in cnts:
        c = c[:, 0, :]
        on = P[c[:, 1], c[:, 0]]
        if on.sum() < 8:
            continue
        # runs of consecutive border points (wrapping)
        idx = np.nonzero(on)[0]
        runs, start = [], idx[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if b != a + 1:
                runs.append((start, a)); start = b
        runs.append((start, idx[-1]))
        if len(runs) > 1 and runs[0][0] == 0 and runs[-1][1] == len(c) - 1:
            runs[0] = (runs[-1][0] - len(c), runs[0][1]); runs.pop()
        for a, b in runs:
            ii = np.arange(a, b + 1) % len(c)
            if len(ii) < 8:
                continue
            pts = c[ii].astype(np.float32)
            # normals from the contour itself (smoothed tangent), pointing A -> B
            sm = cv2.GaussianBlur(pts[None], (0, 0), sigmaX=4, sigmaY=0)[0] if len(pts) > 12 else pts
            t = np.gradient(sm, axis=0)
            t /= np.hypot(t[:, 0], t[:, 1])[:, None] + 1e-6
            nrm2 = np.stack([t[:, 1], -t[:, 0]], 1)
            px_, py_ = pts[:, 0].astype(int), pts[:, 1].astype(int)
            flip = (nrm2[:, 0] * nx[py_, px_] + nrm2[:, 1] * ny[py_, px_]) < 0
            nrm2[flip] *= -1
            n_ = len(pts)
            if flatten > 0:
                smf = cv2.GaussianBlur(pts[None], (0, 0), sigmaX=flatten, sigmaY=0)[0]
                kk = ((smf - pts) * nrm2).sum(1)
            else:
                sx = pts[:, 0:1] + ks[None] * nrm2[:, 0:1]
                sy = pts[:, 1:2] + ks[None] * nrm2[:, 1:2]
                vals = cv2.remap(groove, sx.astype(np.float32), sy.astype(np.float32), cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
                gain = vals / spread - near * np.abs(ks)[None] / band
                # DP: maximise gain - jump * |dk|
                n_, K = gain.shape
                jump = 0.6
                pen = jump * np.abs(ks[:, None] - ks[None, :])
                acc = gain[0].copy()
                back = np.zeros((n_, K), np.int32)
                for i in range(1, n_):
                    tot = acc[None, :] - pen  # [to, from]
                    back[i] = tot.argmax(1)
                    acc = tot.max(1) + gain[i]
                path = np.zeros(n_, np.int32)
                path[-1] = int(acc.argmax())
                for i in range(n_ - 1, 0, -1):
                    path[i - 1] = back[i, path[i]]
                kk = ks[path]
            # fade to 0 at the run's ends (where the seam meets the garment's outline)
            ramp = np.minimum(1.0, np.minimum(np.arange(n_), np.arange(n_)[::-1]) / max(3.0, smooth))
            kk = cv2.GaussianBlur(kk[None].astype(np.float32), (0, 0), sigmaX=max(1.0, smooth / 4), sigmaY=0)[0] * ramp
            kP[py_, px_] = kk
            have[py_, px_] = True
    py, px = np.nonzero(have)
    if not len(py):
        raise PixelError("no border run long enough in the box")
    P = have
    # every px of the strip takes the offset of its nearest border px
    _, near_lab = cv2.distanceTransformWithLabels((~P).astype(np.uint8), cv2.DIST_L2, 5,
                                                   labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(int(near_lab.max()) + 1, np.float32)
    lut[near_lab[py, px]] = kP[py, px]
    kq = lut[near_lab]
    dP = cv2.distanceTransform((~P).astype(np.uint8), cv2.DIST_L2, 5)
    strip = (A | B) & (dP <= band + 2)
    newA = strip & (sdf + kq > 0)
    out_sub = sub.copy()
    vb = None if other is None else label_value(other)
    grow = newA & B
    if grow.any():
        out_sub[grow] = v
    shrink = strip & A & ~newA
    if shrink.any():
        if vb is None:  # give A's px to the nearest other piece
            _, nl = cv2.distanceTransformWithLabels((~B).astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
            by, bx = np.nonzero(B)
            lt = np.zeros(int(nl.max()) + 1, sub.dtype)
            lt[nl[by, bx]] = sub[by, bx]
            out_sub[shrink] = lt[nl[shrink]]
        else:
            out_sub[shrink] = vb
    out = lab.copy()
    keep = np.zeros(lab.shape, bool)
    keep[y0:y1, x0:x1] = True
    full = lab.copy()
    full[Y0:Y1, X0:X1] = out_sub
    out[keep] = full[keep]
    return out


WAVE_SIGMA = 15.0  # px of arc: a seam follows its own course smoothed this much; waves of ~10-40 px go


def flatten_seams(lab: np.ndarray, sigma: float = WAVE_SIGMA, box=None) -> np.ndarray:
    """Every piece / piece seam (or those in `box`) moved onto its own course smoothed along it: no waves."""
    h, w = lab.shape
    blank = np.zeros((h, w, 3), np.uint8)
    out = lab
    vals = [int(v) for v in np.unique(lab[lab > 0])]
    k3 = np.ones((3, 3), np.uint8)
    for i, a in enumerate(vals):
        da = cv2.dilate((out == a).astype(np.uint8), k3).astype(bool)
        for b in vals[i + 1:]:
            touch = da & (out == b)
            if touch.sum() < 12:
                continue
            ys, xs = np.nonzero(touch)
            bx = [xs.min() - 4, ys.min() - 4, xs.max() + 5, ys.max() + 5]
            if box is not None:
                bb = box_of(box, w, h)
                bx = [max(bx[0], bb[0]), max(bx[1], bb[1]), min(bx[2], bb[2]), min(bx[3], bb[3])]
                if bx[2] - bx[0] < 4 or bx[3] - bx[1] < 4:
                    continue
            try:
                out = refine_seam(out, blank, bx, a, b, band=8, smooth=4.0, flatten=sigma)
            except PixelError:
                continue
    return out


def wavy_seams(lab: np.ndarray, sigma: float = WAVE_SIGMA) -> np.ndarray:
    """Seam px off the seam's own smoothed course by more than 1.5 px (waves, wobbles): flatten_seams moves them.
    A smooth curve sits within ~1 px of its own smoothed course (the curve tightens a little): not counted."""
    f = flatten_seams(lab, sigma)
    ch = f != lab
    if not ch.any():
        return ch
    right, down = borders(f)
    seam = (right | down) & (f > 0)
    dist = cv2.distanceTransform((~seam).astype(np.uint8), cv2.DIST_L2, 3)
    return _clusters(ch & (dist > 1.5), 8)


BAND_PIECES = ("collar", "cuff", "hem")  # sewn bands: an even width all along


def uneven_bands(lab: np.ndarray) -> np.ndarray:
    """Seam px of a band piece (collar, cuff, hem band) where the band is clearly wider / narrower than its usual
    width (off its local mean along ~60 px of seam by > max(2.5 px, 12%)): the seam kinks (an occluder crossing it, the image model's step)."""
    out = np.zeros(lab.shape, bool)
    k3 = np.ones((3, 3), np.uint8)
    for name in BAND_PIECES:
        try:
            v = label_value(name)
        except PixelError:
            continue
        m = lab == v
        if m.sum() < 200:
            continue
        g = lab > 0
        # the band's free edge (onto not garment) and its sewn edge (onto another piece)
        free = m & (cv2.dilate((~g).astype(np.uint8), k3) > 0)
        sewn = m & (cv2.dilate((g & ~m).astype(np.uint8), k3) > 0) & ~free
        if free.sum() < 20 or sewn.sum() < 20:
            continue
        # where the band ends at the garment's outline (a collar at the shoulder) it tapers: not counted
        triple = free & (cv2.dilate((g & ~m).astype(np.uint8), k3) > 0)
        if triple.any():
            sewn &= cv2.distanceTransform((~triple).astype(np.uint8), cv2.DIST_L2, 3) > 25
        if sewn.sum() < 20:
            continue
        dmap = cv2.distanceTransform((~free).astype(np.uint8), cv2.DIST_L2, 3)
        # the width against its own mean along ~60 px of the seam (it may change slowly with the view): a jump is
        # a kink
        wsum = cv2.boxFilter(np.where(sewn, dmap, 0).astype(np.float32), -1, (61, 61), normalize=False)
        wcnt = cv2.boxFilter(sewn.astype(np.float32), -1, (61, 61), normalize=False)
        local = wsum / np.maximum(wcnt, 1)
        med = float(np.median(dmap[sewn]))
        bad = sewn & ((np.abs(dmap - local) > np.maximum(2.5, 0.12 * local)) |
                      (np.abs(dmap - med) > max(3.0, 0.15 * med)))
        out |= bad
    return _clusters(out, 8)


def _band_parts(lab: np.ndarray, v: int):
    """(band mask, its free edge, its sewn edge away from the ends, the band's median width) or None."""
    k3 = np.ones((3, 3), np.uint8)
    m = lab == v
    if m.sum() < 200:
        return None
    g = lab > 0
    free = m & (cv2.dilate((~g).astype(np.uint8), k3) > 0)
    sewn = m & (cv2.dilate((g & ~m).astype(np.uint8), k3) > 0) & ~free
    triple = free & (cv2.dilate((g & ~m).astype(np.uint8), k3) > 0)
    if triple.any():
        sewn &= cv2.distanceTransform((~triple).astype(np.uint8), cv2.DIST_L2, 3) > 25
    if free.sum() < 20 or sewn.sum() < 20:
        return None
    dmap = cv2.distanceTransform((~free).astype(np.uint8), cv2.DIST_L2, 3)
    return m, free, triple, dmap, float(np.median(dmap[sewn]))


def even_bands(lab: np.ndarray) -> np.ndarray:
    """Bands flagged by uneven_bands made one width: the sewn seam put at the band's median width from its free
    edge (a collar's inner edge onto the neck), away from where it ends at the outline; then smoothed."""
    bad = uneven_bands(lab)
    if not bad.any():
        return lab
    out = lab.copy()
    for name in BAND_PIECES:
        try:
            v = label_value(name)
        except PixelError:
            continue
        if not (bad & (lab == v)).any():
            continue
        parts = _band_parts(out, v)
        if parts is None:
            continue
        m, free, triple, dmap, med = parts
        g = out > 0
        # the band's reach: px close to its free edge, not near its ends, on the band or on a piece next to it
        reach = g & (dmap <= med + 12)
        if triple.any():
            reach &= cv2.distanceTransform((~triple).astype(np.uint8), cv2.DIST_L2, 3) > 25
        near_band = cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
        reach &= near_band
        grow = reach & ~m & (dmap <= med)
        shrink = reach & m & (dmap > med)
        out[grow] = v
        if shrink.any():
            tmp = out.copy()
            tmp[shrink] = 0
            tmp[m & ~shrink] = 0  # the band itself is no neighbour to give px to
            tmp[grow] = 0
            filled = _join_nearest(tmp, shrink)
            out[shrink] = filled[shrink]
        ys, xs = np.nonzero(out == v)
        bx = [xs.min() - 20, ys.min() - 20, xs.max() + 21, ys.max() + 21]
        out = smooth_seams(out, bx)
    return out


SEAM_SIGMA = 5.0  # px: piece/piece seams smoother than this; steps and teeth under ~2 sigma go (3 left 3-5 px steps)


def _clusters(flag: np.ndarray, min_px: int = 6) -> np.ndarray:
    """`flag` without lone px: a px or two along a curve is rounding, not a step - only clusters of >= min_px."""
    n, cc, _st, _ = cv2.connectedComponentsWithStats(cv2.dilate(flag.astype(np.uint8), np.ones((7, 7), np.uint8)))
    big = [i for i in range(1, n) if flag[cc == i].sum() >= min_px]
    return np.isin(cc, big) & flag


def _smooth(lab: np.ndarray, box, sigma: float, passes: int, only_ragged: bool, outline: bool) -> np.ndarray:
    where = None
    if only_ragged:
        rg = _clusters(ragged_outline(lab) if outline else ragged_seams(lab))
        if not rg.any():
            return lab
        r = int(np.ceil(3 * sigma)) + 2
        where = cv2.dilate(rg.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)
    out = lab
    for _ in range(max(1, int(passes))):
        out = _smooth_seams_once(out, box, sigma, where, outline)
    for v in np.unique(lab[lab > 0]):
        n = int((lab == v).sum())
        if (out == v).sum() < 0.75 * n:
            keep = (lab == v) | ((out == v) & (lab != v))
            out = np.where(keep, lab, out)
    return out


def smooth_seams(lab: np.ndarray, box=None, sigma: float = SEAM_SIGMA, passes: int = 2,
                 only_ragged: bool = False) -> np.ndarray:
    """The borders between two pieces made smooth (no steps, teeth or small islands): near a seam each piece px
    takes the piece with the most weight round it (Gaussian `sigma`), `passes` times. Never touches the garment's
    outline (px off the garment stay off, garment px stay on a piece) and, with `box`, only px inside it; a piece
    that would lose over a quarter of its px (a thin strip under ~2 sigma wide) is left as it was. `only_ragged`:
    only round what ragged_seams flags (a clean map comes back unchanged: smoothing again and again would slowly
    pull every curve in)."""
    return _smooth(lab, box, sigma, passes, only_ragged, False)


OUTLINE_SIGMA = 2.0  # px: the garment's outline keeps its shape (cuff corners, fingers) - only teeth and notches go


def smooth_outline(lab: np.ndarray, box=None, sigma: float = OUTLINE_SIGMA, passes: int = 1,
                   only_ragged: bool = False) -> np.ndarray:
    """The garment's outline (piece / not garment) made smooth the same way: teeth, notches, 1-3 px spurs onto
    skin or wall go, the line stays where it was."""
    return _smooth(lab, box, sigma, passes, only_ragged, True)


def smooth_borders(lab: np.ndarray, box=None, only_ragged: bool = False) -> np.ndarray:
    """smooth_seams then smooth_outline: no ragged border anywhere (the harness every edit and build ends with)."""
    return smooth_outline(smooth_seams(lab, box, only_ragged=only_ragged), box, only_ragged=only_ragged)


def harness(lab: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """Every basic border defect the checks know, fixed in order: stray patches, cloth left out / skin taken in
    and the outline on the colour change (snap_outline), uneven bands (a kinked collar seam), wavy seams, then
    ragged seams and outline. Each step only acts where its check flags something, so a clean map stays."""
    out = snap_outline(lab, photo)
    out = even_bands(out)
    wv = wavy_seams(out)
    if wv.any():
        n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(wv.astype(np.uint8), np.ones((31, 31), np.uint8)))
        for i in range(1, n):
            x, y, w_, h_, _a = st[i]
            out = flatten_seams(out, box=[x - 20, y - 20, x + w_ + 20, y + h_ + 20])
    out = smooth_borders(out, only_ragged=True)
    out = fill_nicks(out)
    # smoothing may round a corner of cloth back off (the armpit under a sleeve's hem): add it back, no smoothing
    for _ in range(2):
        lo = cloth_left_out(out, photo)
        if not lo.any():
            break
        out = _join_nearest(out, lo)
    out = fill_nicks(out)
    # a band's rim past its tip is a 2-3 px line: fill_nicks takes it for a spike - put it back last
    return _join_nearest(out, band_tip_rims(out, photo))


BRIDGE_PX = 11  # a thin thing in front of the garment (a necklace chain) up to about this wide is looked across


def bridge_mask(mask: np.ndarray, free: np.ndarray, k: int = BRIDGE_PX) -> np.ndarray:
    """`mask` with the `free` px (not garment) a thin thing in front cut out of it put back: a necklace across the
    collar, a chain hanging on the body. Only for the piece's shape (outline, mesh, grid); what is printed stays the
    painted px, so the chain shows over the print like an arm does."""
    m = mask.astype(np.uint8)
    if not m.any():
        return mask.astype(bool)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    return mask.astype(bool) | (closed & free)


def bridge_labels(lab: np.ndarray, k: int = BRIDGE_PX) -> np.ndarray:
    """The label map as the pieces' shapes see it: every not-garment gap a thin thing in front cuts into or across a
    piece belongs to that piece (bridge_mask). labels.png itself keeps the gap: it is the print's mask."""
    out = lab.copy()
    vals, cnt = np.unique(lab[lab > 0], return_counts=True)
    for v in vals[np.argsort(-cnt)]:  # the big pieces first: a gap between two goes to the bigger
        add = bridge_mask(lab == v, out == 0, k) & (out == 0)
        out[add] = v
    return out


def islands(lab: np.ndarray, keep_frac: float = 0.05) -> np.ndarray:
    """Px of a piece cut off from its main body (a component under keep_frac of the piece's largest one): a stray
    patch of collar on the neck, a fleck of sleeve on the body. A part cut off only by a thin thing in front (the
    collar's end past a necklace) is not one: the parts are counted across such gaps (bridge_labels)."""
    out = np.zeros(lab.shape, bool)
    geo = bridge_labels(lab)
    for v in np.unique(lab[lab > 0]):
        n, cc, st, _ = cv2.connectedComponentsWithStats((geo == v).astype(np.uint8), connectivity=8)
        if n <= 2:
            continue
        big = st[1:, 4].max()
        small = [i for i in range(1, n) if st[i, 4] < keep_frac * big]
        if small:
            out |= np.isin(cc, small) & (lab == v)
    return out


def drop_islands(lab: np.ndarray, photo: np.ndarray | None = None) -> np.ndarray:
    """islands() gone: each stray patch joins the piece round it, or - on skin / wall (not cloth coloured) or with
    nothing round it but not-garment - leaves the garment."""
    isl = islands(lab)
    if not isl.any():
        return lab
    out = lab.copy()
    n, cc = cv2.connectedComponents(isl.astype(np.uint8))
    hsv = cv2.cvtColor(photo, cv2.COLOR_RGB2HSV) if photo is not None else None
    k = np.ones((3, 3), np.uint8)
    for i in range(1, n):
        m = cc == i
        ring = cv2.dilate(m.astype(np.uint8), k).astype(bool) & ~m
        around = lab[ring]
        clothy = hsv is None or float(np.median(hsv[..., 1][m])) < CLOTH_SAT
        pieces = around[(around > 0) & (around != lab[m][0])]
        if clothy and len(pieces) >= 0.5 * len(around) and len(pieces):
            vals, cnt = np.unique(pieces, return_counts=True)
            out[m] = vals[cnt.argmax()]
        else:
            out[m] = 0
    return out


CLOTH_SAT, CLOTH_VAL = 60, 130  # white garment photo: cloth + its grey contour S < 60, V > 130; wall / skin S > 95, skin in shade
# (a neck) S 65-90;
# darker grey is shadow (an armpit gap) - not counted


def _outside_sat(g: np.ndarray, hsv: np.ndarray, ring=(6, 20)) -> np.ndarray:
    """Mean HSV saturation of the not-garment px `ring` px out, round each px (~25 px box)."""
    dout = cv2.distanceTransform(1 - g, cv2.DIST_L2, 3)
    r = ((g == 0) & (dout >= ring[0]) & (dout <= ring[1])).astype(np.float32)
    k = (2 * ring[1] + 1,) * 2
    return cv2.boxFilter(hsv[..., 1].astype(np.float32) * r, -1, k, normalize=False) / np.maximum(
        cv2.boxFilter(r, -1, k, normalize=False), 1)


def cloth_like(lab: np.ndarray, photo: np.ndarray, parts: bool = False):
    """px that are the white garment's cloth by colour: pale (S < CLOTH_SAT, V > CLOTH_VAL), or its darker contour
    / shaded side turning away (S < WHITE_SKIN_SAT, not black, clearly less saturated than the skin / wall just
    outside: S <= outside mean - 30, outside mean >= 110)."""
    g = (lab > 0).astype(np.uint8)
    hsv = cv2.cvtColor(photo, cv2.COLOR_RGB2HSV)
    S, V = hsv[..., 1].astype(np.float32), hsv[..., 2]
    ms = _outside_sat(g, hsv)
    pale = (S < CLOTH_SAT) & (V > CLOTH_VAL)
    contour = (S < WHITE_SKIN_SAT) & (V > 45) & (V <= CLOTH_VAL) & (ms >= 110) & (S <= ms - 30)
    return (pale, contour) if parts else pale | contour


def cloth_left_out(lab: np.ndarray, photo: np.ndarray, band: int = 6) -> np.ndarray:
    """Not-garment px within `band` of the outline that look like the white garment's cloth (cloth_like: pale, or
    its grey contour / shaded side next to skin) and touch it: a strip of the garment left out (a shoulder's top
    edge, the body's side in shadow beside an arm)."""
    g = (lab > 0).astype(np.uint8)
    dout = cv2.distanceTransform(1 - g, cv2.DIST_L2, 3)
    hsv = cv2.cvtColor(photo, cv2.COLOR_RGB2HSV)
    pale, contour = cloth_like(lab, photo, parts=True)
    near = (g == 0) & (dout <= band) & (_outside_sat(g, hsv, (4, 12)) >= 90)
    # only where what lies outside is tinted (skin, a beige wall: mean S >= 90 a few px out): against a white or
    # grey wall saturation tells nothing
    out = np.zeros(lab.shape, bool)
    touch_ = cv2.dilate(g, np.ones((3, 3), np.uint8)).astype(bool)
    for cand, reach in ((near & pale, 0.0), (near & contour, 3.0)):
        if not cand.any():
            continue
        n, cc = cv2.connectedComponents(cand.astype(np.uint8))
        # a strip along the outline touches it over a length; a thin thing crossing it (a necklace on the collar)
        # touches it over its own width only: >= 8 px of contact
        ids, cnt = np.unique(cc[touch_ & cand], return_counts=True)
        keep = ids[(ids > 0) & (cnt >= 8)]
        if reach:  # the shaded side is a strip px wide; a 1-2 px rim is the photo's own blended edge
            far = np.zeros(n, np.float32)
            np.maximum.at(far, cc[cand], dout[cand])
            keep = keep[far[keep] >= reach]
        out |= np.isin(cc, keep) & (cc > 0)
    return out | band_tip_rims(lab, photo)


TIP_REACH, TIP_FRAC = 25, 0.3  # px a band's rim may run on past its tip; band px share round a tip (mid edge ~0.5)


def band_tip_rims(lab: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """Pale cloth px (not garment) running on from the TIP of a band (a collar's end where it turns behind the
    neck: its top rim, 2-3 px wide, curves on to the back): the band's own rim left out. Told from a necklace or a
    blended edge by where it touches - at the band's pointed end (band px under TIP_FRAC of a 13 px box round the
    contact), not along its edge - and only up to TIP_REACH px from the band."""
    hsv = cv2.cvtColor(photo, cv2.COLOR_RGB2HSV)
    pale = (lab == 0) & (hsv[..., 1] < CLOTH_SAT + 10) & (hsv[..., 2] > CLOTH_VAL + 20)
    out = np.zeros(lab.shape, bool)
    k3 = np.ones((3, 3), np.uint8)
    for name in BAND_PIECES:
        try:
            v = label_value(name)
        except PixelError:
            continue
        A = (lab == v).astype(np.uint8)
        if A.sum() < 50:
            continue
        cand = pale & (cv2.distanceTransform(1 - A, cv2.DIST_L2, 3) <= TIP_REACH)
        if not cand.any():
            continue
        n, cc = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
        touch = cv2.dilate(A, k3).astype(bool) & cand
        sat_out = _outside_sat((lab > 0).astype(np.uint8), hsv, (4, 12))
        other = cv2.dilate(((lab > 0) & (lab != v)).astype(np.uint8), k3).astype(bool)
        for i in np.unique(cc[touch]):
            if i == 0:
                continue
            m = cc == i
            t = touch & m
            if not 6 <= m.sum() <= 4 * TIP_REACH or (t & other).sum() > 0.5 * t.sum():
                continue
            # a rim is a line 2-3 px thick against skin / a tinted wall (a white wall is pale too: no telling)
            if cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3).max() > 2.5 or sat_out[m].mean() < 90:
                continue
            ys, xs = np.nonzero(t)
            cy, cx = int(ys.mean()), int(xs.mean())
            if A[max(0, cy - 6):cy + 7, max(0, cx - 6):cx + 7].mean() < TIP_FRAC:
                out |= m
    return out


def band_rim_zone(lab: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """Px round the thin, pale parts of a band (what a 5 px opening takes off it: a rim past its tip), +-2 px."""
    hsv = cv2.cvtColor(photo, cv2.COLOR_RGB2HSV)
    pale = (hsv[..., 1] < CLOTH_SAT + 10) & (hsv[..., 2] > CLOTH_VAL + 20)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out = np.zeros(lab.shape, bool)
    for name in BAND_PIECES:
        try:
            v = label_value(name)
        except PixelError:
            continue
        A = (lab == v).astype(np.uint8)
        thin = A.astype(bool) & ~cv2.morphologyEx(A, cv2.MORPH_OPEN, k).astype(bool) & pale
        n, cc, st, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
        big = [i for i in range(1, n) if st[i, 4] >= 6]
        if big:
            out |= cv2.dilate(np.isin(cc, big).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return out


def _join_nearest(lab: np.ndarray, add: np.ndarray) -> np.ndarray:
    """`add` px (not garment now) given to their nearest piece."""
    out = lab.copy()
    if not add.any():
        return out
    _, idx = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 3,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(lab > 0)
    val = np.zeros(int(idx.max()) + 1, lab.dtype)
    val[idx[ys, xs]] = lab[ys, xs]
    out[add] = val[idx[add]]
    return out


WALL_SAT = 115  # white garment photo: a bright px this saturated is wall / skin, never cloth (cloth S < 100)


def wall_px(lab: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """Bright (V > CLOTH_VAL), saturated (S >= WALL_SAT) px next to neutral cloth: wall / skin on the white garment
    photo. Only where the garment px nearby are neutral: a coloured garment (an original photo) is saturated itself."""
    hsv = cv2.cvtColor(photo, cv2.COLOR_RGB2HSV)
    wall = (hsv[..., 1] >= WALL_SAT) & (hsv[..., 2] > CLOTH_VAL)
    g = (lab > 0).astype(np.uint8)
    din = cv2.distanceTransform(g, cv2.DIST_L2, 3)
    ring = ((g > 0) & (din >= 4) & (din <= 16)).astype(np.float32)
    ms = cv2.boxFilter(hsv[..., 1].astype(np.float32) * ring, -1, (41, 41), normalize=False) / np.maximum(
        cv2.boxFilter(ring, -1, (41, 41), normalize=False), 1)
    return wall & (ms < CLOTH_SAT + 30) & (cv2.boxFilter(ring, -1, (41, 41), normalize=False) > 3)


def tinted_edge(lab: np.ndarray, photo: np.ndarray, rounds: int = 6) -> np.ndarray:
    """Garment px peeled off the outline, round by round (up to `rounds` px deep), while bright (V > CLOTH_VAL) and
    saturated (S >= WALL_SAT): a beige wall / skin strip labelled garment. The dark contour line stays (V low)."""
    wall = wall_px(lab, photo)
    g = (lab > 0).astype(np.uint8)
    tot = np.zeros(lab.shape, bool)
    k = np.ones((3, 3), np.uint8)
    for _ in range(rounds):
        cut = (g > 0) & (cv2.erode(g, k, borderType=cv2.BORDER_REPLICATE) == 0) & wall
        if not cut.any():
            break
        g[cut] = 0
        tot |= cut
    return tot


def peel_tinted(lab: np.ndarray, photo: np.ndarray, box=None) -> np.ndarray:
    cut = tinted_edge(lab, photo)
    if box is not None:
        h, w = lab.shape
        x0, y0, x1, y1 = box_of(box, w, h)
        m = np.zeros((h, w), bool)
        m[y0:y1, x0:x1] = True
        cut &= m
    if not cut.any():
        return lab
    out = lab.copy()
    out[cut] = 0
    return out


def snap_outline(lab: np.ndarray, photo: np.ndarray, box=None, band: int = 3, ring: tuple = (4, 12)) -> np.ndarray:
    """The garment's outline put where the photo's colour changes: each px within `band` of the outline goes to the
    side whose local colour it is closer to - the mean of the garment px `ring` px inside vs the not-garment px
    `ring` px outside, round it (~2 ring[1] px). On the white garment photo the cloth (white / grey, its dark contour
    line too) and skin / wall separate well; the px that change join the nearest piece. Then smooth_outline."""
    h, w = lab.shape
    lab = drop_islands(lab, photo)
    # first the cloth strips left out (up to 6 px, a few rounds as each round reaches further)
    for _ in range(3):
        lo = cloth_left_out(lab, photo)
        if box is not None:
            bx0, by0, bx1, by1 = box_of(box, w, h)
            m = np.zeros((h, w), bool)
            m[by0:by1, bx0:bx1] = True
            lo &= m
        if not lo.any():
            break
        lab = _join_nearest(lab, lo)
    lab = peel_tinted(lab, photo, box)
    g = (lab > 0).astype(np.uint8)
    din = cv2.distanceTransform(g, cv2.DIST_L2, 3)
    dout = cv2.distanceTransform(1 - g, cv2.DIST_L2, 3)
    near = ((g > 0) & (din <= band)) | ((g == 0) & (dout <= band))
    if box is not None:
        x0, y0, x1, y1 = box_of(box, w, h)
        inbox = np.zeros((h, w), bool)
        inbox[y0:y1, x0:x1] = True
        near &= inbox
    if not near.any():
        return lab
    a, b = ring
    f = photo.astype(np.float32)
    k = (2 * b + 1, 2 * b + 1)
    def local_mean(sel):
        m = sel.astype(np.float32)
        n = cv2.boxFilter(m, -1, k, normalize=False)
        s_ = np.stack([cv2.boxFilter(f[..., c] * m, -1, k, normalize=False) for c in range(3)], -1)
        return s_ / np.maximum(n, 1)[..., None], n
    mi, ni = local_mean((g > 0) & (din >= a) & (din <= b))
    mo, no = local_mean((g == 0) & (dout >= a) & (dout <= b))
    # skin labelled garment: px within 2 ring px of the outline clearly tinted (S >= 65) next to neutral cloth
    sat = cv2.cvtColor(photo, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
    msat, _ = local_mean((g > 0) & (din >= a) & (din <= b))
    msat = cv2.cvtColor(np.clip(msat, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)[..., 1]
    tinted = (g > 0) & (din <= b) & (sat >= 65) & (msat < 25) & (ni > 3)
    if box is not None:
        tinted &= inbox
    if tinted.any():
        lab = lab.copy()
        lab[tinted] = 0
        g = (lab > 0).astype(np.uint8)
        din = cv2.distanceTransform(g, cv2.DIST_L2, 3)
        dout = cv2.distanceTransform(1 - g, cv2.DIST_L2, 3)
        near = ((g > 0) & (din <= band)) | ((g == 0) & (dout <= band))
        if box is not None:
            near &= inbox
        mi, ni = local_mean((g > 0) & (din >= a) & (din <= b))
        mo, no = local_mean((g == 0) & (dout >= a) & (dout <= b))
    ok = near & (ni > 3) & (no > 3)
    di = np.linalg.norm(f - mi, axis=-1)
    do = np.linalg.norm(f - mo, axis=-1)
    # a px on the edge is a blend of both: it stays unless clearly one side (cloth px count, skin px go)
    out = lab.copy()
    hsv_ = cv2.cvtColor(photo, cv2.COLOR_RGB2HSV)
    clothlike = cloth_like(lab, photo)  # what cloth_left_out would add back
    out[ok & (do < 0.6 * di) & (lab > 0) & ~clothlike] = 0
    grow = ok & (di < 0.8 * do) & (lab == 0) & ~wall_px(lab, photo)
    out = _join_nearest(out, grow)
    out = smooth_outline(out, box)
    # smoothing may round a corner back over a wall px
    return peel_tinted(out, photo, box)


def ragged_outline(lab: np.ndarray, sigma: float = OUTLINE_SIGMA) -> np.ndarray:
    """Outline px off the garment's smoothed outline (teeth, notches, spurs)."""
    return _smooth_seams_once(lab, None, sigma, None, True) != lab


def _smooth_seams_once(lab: np.ndarray, box, sigma: float, where: np.ndarray | None = None,
                       outline: bool = False) -> np.ndarray:
    """One majority pass over the piece / piece seams, or (`outline`) over the garment's outline."""
    h, w = lab.shape
    g = lab > 0
    r = int(np.ceil(2.5 * sigma)) + 1
    seam = np.zeros((h, w), bool)
    right, down = lab[:, :-1] != lab[:, 1:], lab[:-1] != lab[1:]
    if outline:
        rk, dk = right & (g[:, :-1] != g[:, 1:]), down & (g[:-1] != g[1:])
    else:
        rk, dk = right & g[:, :-1] & g[:, 1:], down & g[:-1] & g[1:]
    seam[:, :-1] |= rk
    seam[:, 1:] |= rk
    seam[:-1] |= dk
    seam[1:] |= dk
    if box is not None:
        x0, y0, x1, y1 = box_of(box, w, h)
        inbox = np.zeros((h, w), bool)
        inbox[y0:y1, x0:x1] = True
        seam &= inbox
    if where is not None:
        seam &= where
    if not seam.any():
        return lab
    band = cv2.dilate(seam.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)
    if not outline:
        band &= g
    if box is not None:
        band &= inbox
    if where is not None:
        band &= where
    ys, xs = np.nonzero(band)
    Y0, Y1 = max(0, ys.min() - r), min(h, ys.max() + r + 1)
    X0, X1 = max(0, xs.min() - r), min(w, xs.max() + r + 1)
    sub = lab[Y0:Y1, X0:X1]
    sb = band[Y0:Y1, X0:X1]
    best = np.full(sub.shape, -1.0, np.float32)
    pick = sub.copy()
    for v in np.unique(sub[sb]):
        wv = cv2.GaussianBlur((sub == v).astype(np.float32), (0, 0), sigma)
        up = sb & (wv > best)
        best[up] = wv[up]
        pick[up] = v
    out = lab.copy()
    o = out[Y0:Y1, X0:X1]
    o[sb] = pick[sb]
    return out


RAGGED_SIGMA = 3.0  # the check's scale: steps and teeth flip under it, a smooth curve barely moves


def ragged_seams(lab: np.ndarray, sigma: float = RAGGED_SIGMA) -> np.ndarray:
    """Seam px off their own smoothed line (one smoothing pass at `sigma` changes them): ragged piece/piece
    borders - steps, teeth, spurs; a smooth seam (even a curved one) has ~none. The corner where a seam meets
    the garment's outline (within 2 sigma of it) always rounds a little: not counted."""
    out = _smooth_seams_once(lab, None, sigma) != lab
    near_out = cv2.distanceTransform((lab > 0).astype(np.uint8), cv2.DIST_L2, 3) <= 2 * sigma
    return out & ~near_out


NICK_W = 2  # px: a run this narrow across a border (along a row or a column) is a nick or a spike, never a shape
WEDGE_W = 3  # px: background this narrow between two pieces is a slit left by two borders, not a real gap


def _nick_runs(lab: np.ndarray, max_w: int = NICK_W, axes=(1, 0)) -> tuple[np.ndarray, np.ndarray]:
    """(flag, fill): px in a run of <= max_w px along a row or column, with the px at both ends of the run
    - the same other label (a notch into a piece, a spike out of it, a 1-2 px step back and forth), or
    - both on the garment while the run is off it (a hair-thin wedge of background poking in between two pieces).
    fill = the label the run should take (the left / upper end's)."""
    flag = np.zeros(lab.shape, bool)
    fill = lab.copy()
    for ax in axes:
        L = lab if ax == 1 else lab.T
        n = L.shape[1]
        F = np.zeros(L.shape, bool)
        V = L.copy()
        for w in range(1, max(max_w, WEDGE_W) + 1):
            if n <= w + 1:
                break
            a, b = L[:, :n - w - 1], L[:, w + 1:]
            same = a == b
            wedge = (a > 0) & (b > 0) & (a != b)
            run_same = np.ones(a.shape, bool)
            run_off = np.ones(a.shape, bool)
            for k in range(1, w + 1):
                mid = L[:, k:n - w - 1 + k]
                run_same &= mid != a
                run_off &= mid == 0
            hit = (wedge & run_off) if w > max_w else (same & run_same) | (wedge & run_off)
            for k in range(1, w + 1):
                sl = (slice(None), slice(k, n - w - 1 + k))
                F[sl] |= hit
                V[sl] = np.where(hit, a, V[sl])
        if ax == 0:
            F, V = F.T, V.T
        flag |= F
        fill = np.where(F, V, fill)
    return flag, fill


def nicks(lab: np.ndarray) -> np.ndarray:
    """Border px in a 1-2 px nick, spike or hair-thin wedge (_nick_runs): the small teeth a person sees along a
    border that a smoothing pass at the border's scale leaves (it rounds wide steps, not single-px ones)."""
    return _nick_runs(lab)[0]


def fill_nicks(lab: np.ndarray, rounds: int = 4) -> np.ndarray:
    """nicks() gone: each run takes the label at its ends, rows then columns (one direction at a time: a spike
    seen across both would be filled two ways at once). Never moves a border more than NICK_W px and a clean map
    comes back unchanged (no drift on repeated runs)."""
    out = lab
    for _ in range(rounds):
        moved = False
        for ax in (1, 0):
            f, v = _nick_runs(out, axes=(ax,))
            if f.any():
                out = np.where(f, v, out)
                moved = True
        if not moved:
            break
    return out


def refine_grabcut(lab: np.ndarray, photo: np.ndarray, box, piece, band: int = 6) -> np.ndarray:
    """Inside `box`, `piece` against everything else decided again by GrabCut on the photo in a +-band px strip
    round its border (deeper: as it is)."""
    h, w = lab.shape
    v = label_value(piece)
    x0, y0, x1, y1 = box_of(box, w, h)
    X0, Y0, X1, Y1 = box_of([x0, y0, x1, y1], w, h, 4 * band)
    sub = lab[Y0:Y1, X0:X1]
    fg = (sub == v).astype(np.uint8)
    if fg.sum() < 20 or fg.all():
        raise PixelError(f"{piece} is (almost) absent or fills the whole box")
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1,) * 2)
    mask = np.full(fg.shape, cv2.GC_BGD, np.uint8)
    mask[cv2.dilate(fg, k) > 0] = cv2.GC_PR_BGD
    mask[fg > 0] = cv2.GC_PR_FGD
    mask[cv2.erode(fg, k) > 0] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(0)  # GrabCut's k-means is random: the same photo, the same map
    cv2.grabCut(np.ascontiguousarray(cv2.cvtColor(photo[Y0:Y1, X0:X1], cv2.COLOR_RGB2BGR)), mask, None, bgd, fgd, 4,
                cv2.GC_INIT_WITH_MASK)
    new_fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    out_sub = sub.copy()
    gained = new_fg & (sub != v)
    lost = ~new_fg & (sub == v)
    out_sub[gained] = v
    if lost.any():  # what it gives up goes to the nearest other label
        others = np.where(sub == v, -1, sub)
        out_sub[lost] = _fill_unknown(others, where=others < 0)[lost]
    out = lab.copy()
    out[y0:y1, x0:x1] = out_sub[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    return out


TILE_PROMPT = PAINT_PROMPT + """
This picture is a ZOOMED-IN CROP of a larger photo (enlarged {zoom}x): paint every pixel of it, including panels that
are cut off by the frame, and put the borders exactly on the edges you see - pixel accuracy matters here."""


def refine_repaint(client, lab: np.ndarray, photo: np.ndarray, box, keep_outside: bool = True) -> tuple[np.ndarray, dict]:
    """The image model repaints `box` (with a margin, enlarged to ~1024 px) as a panel map; inside the box the
    map takes its labels (a panel the old map had nowhere near is refused: the model sometimes renames a panel in a
    crop), then the borders are snapped onto the photo. One image call."""
    h, w = lab.shape
    x0, y0, x1, y1 = box_of(box, w, h)
    X0, Y0, X1, Y1 = box_of([x0, y0, x1, y1], w, h, max(16, (x1 - x0 + y1 - y0) // 8))
    crop = photo[Y0:Y1, X0:X1]
    zoom = max(1.0, 1024 / max(crop.shape[:2]))
    big = Image.fromarray(crop).resize((int(crop.shape[1] * zoom), int(crop.shape[0] * zoom)), Image.LANCZOS)
    t0 = time.perf_counter()
    n = len(getattr(client, "usage", []))
    painted = client.edit_image(big, TILE_PROMPT.format(zoom=round(zoom, 1)))
    cost = sum((r.get("cost_usd") or 0) for r in getattr(client, "usage", [])[n:])
    p = np.asarray(painted.convert("RGB").resize(big.size, Image.NEAREST))
    new_big = classify(p)
    votes = np.stack([cv2.resize((new_big == v).astype(np.float32), (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_AREA)
                      for v in range(len(NAMES) + 1)], -1)
    new = np.argmax(votes, -1).astype(np.int32)
    old = lab[Y0:Y1, X0:X1]
    allowed = set(int(v) for v in np.unique(old)) | {0}
    new = np.where(np.isin(new, list(allowed)), new, old)  # no panel out of nowhere
    sub = old.copy()
    sub[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = new[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    sub = snap_labels(sub, crop, (6, 3))
    out = lab.copy()
    out[y0:y1, x0:x1] = sub[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    return out, {"zoom": round(zoom, 2), "ms": round((time.perf_counter() - t0) * 1000), "cost_usd": cost,
                 "changed_px": int((out != lab).sum())}


def inner_borders(lab: np.ndarray) -> np.ndarray:
    """Pixels where two different garment panels touch (not the garment's outline)."""
    b = np.zeros(lab.shape, bool)
    for a, c, sa, sc in ((lab[:, :-1], lab[:, 1:], (slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                         (lab[:-1], lab[1:], (slice(None, -1),), (slice(1, None),))):
        m = (a != c) & (a > 0) & (c > 0)
        b[sa] |= m
        b[sc] |= m
    return b


def border_tiles(lab: np.ndarray, tile: int = 192, max_tiles: int = 24) -> list[list[int]]:
    """Square boxes (x0, y0, x1, y1) covering the panel-to-panel borders, greedily: each next box is centred where
    the most still-uncovered border is. A box's centre half counts as covered (its rim is weighted less)."""
    h, w = lab.shape
    rem = inner_borders(lab).astype(np.float32)
    half, core = tile // 2, tile // 4
    boxes = []
    while len(boxes) < max_tiles and rem.any():
        score = cv2.boxFilter(rem, -1, (2 * core + 1, 2 * core + 1), normalize=False)
        y, x = (int(v) for v in np.unravel_index(int(np.argmax(score)), score.shape))
        if score[y, x] < 8:  # a few stray px: not worth an image call
            break
        cx, cy = min(max(x, half), max(half, w - half)), min(max(y, half), max(half, h - half))
        boxes.append([max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half)])
        rem[max(0, y - core):y + core + 1, max(0, x - core):x + core + 1] = 0
    return boxes


def _remap_to_old(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    """The model names panels per crop (a sleeve cut by the frame may come back as the other sleeve): each panel of
    the repaint takes the old panel it overlaps most; 0 stays 0."""
    out = np.zeros_like(new)
    for v in np.unique(new):
        if v <= 0:
            continue
        under = old[(new == v) & (old > 0)]
        if under.size:
            out[new == v] = np.bincount(under).argmax()
    return out


def repaint_borders(client, lab: np.ndarray, photo: np.ndarray, tile: int = 192, max_tiles: int = 24,
                    band: int = 3, min_shift: float = 6.0) -> tuple[np.ndarray, dict]:
    """The image model repaints zoomed tiles along every panel-to-panel border (border_tiles; each enlarged to
    ~1024 px, so a 1 px step on the map is ~5 px to the model); tiles that moved the borders >= `min_shift` px vote
    (merge_tiles), and only pixels within `band` px of a border, inside the garment, change panel. The outline is
    never touched and no panel the old map lacks there can appear. One image call per tile. Defaults from the 5
    gold photos (round 9, offline on the same Codex answers): 14,743 -> 11,671 errors, every photo lower."""
    t0 = time.perf_counter()
    tiles = repaint_tiles(client, lab, photo, tile, max_tiles)
    out = merge_tiles(lab, tiles, band, min_shift)
    return out, {"tiles": len(border_tiles(lab, tile, max_tiles)), "calls": len(tiles),
                 "ms": round((time.perf_counter() - t0) * 1000), "changed_px": int((out != lab).sum())}


def repaint_tiles(client, lab: np.ndarray, photo: np.ndarray, tile: int = 192,
                  max_tiles: int = 24) -> list[tuple[list[int], np.ndarray]]:
    """(box, the model's panel map of that box, panels named as the old map's) per border tile."""
    k = len(NAMES) + 1
    boxes = border_tiles(lab, tile, max_tiles)

    def one(box):
        x0, y0, x1, y1 = box
        crop, old = photo[y0:y1, x0:x1], lab[y0:y1, x0:x1]
        zoom = max(1.0, 1024 / max(crop.shape[:2]))
        big = Image.fromarray(crop).resize((int(crop.shape[1] * zoom), int(crop.shape[0] * zoom)), Image.LANCZOS)
        try:
            painted = client.edit_image(big, TILE_PROMPT.format(zoom=round(zoom, 1)))
        except Exception:  # noqa: BLE001 - one tile failing leaves its borders as they were
            return None
        p = np.asarray(painted.convert("RGB").resize(big.size, Image.NEAREST))
        nb = classify(p)
        v = np.stack([cv2.resize((nb == i).astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
                      for i in range(k)], -1)
        return [x0, y0, x1, y1], _remap_to_old(np.argmax(v, -1).astype(np.int32), old)

    # the tiles are independent: several image calls at once (~45 s each; 24 in a row took ~18 min a photo)
    workers = max(1, int(os.environ.get("AOP_TILE_WORKERS", "6")))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="aop-tile") as pool:
        results = list(pool.map(one, [tuple(b) for b in boxes]))
    return [r for r in results if r is not None]


def tile_shift(old: np.ndarray, new: np.ndarray) -> float:
    """How far the repaint moved the tile's panel borders: the mean distance (px) from each new panel-to-panel
    border px to the nearest old one (inside the garment); -1 when either has no such border."""
    bo, bn = inner_borders(old), inner_borders(np.where(old > 0, new, 0))
    if not bo.any() or not bn.any():
        return -1.0
    return float(cv2.distanceTransform((~bo).astype(np.uint8), cv2.DIST_L2, 3)[bn].mean())


def merge_tiles(lab: np.ndarray, tiles, band: int = 6, min_shift: float = 0.0) -> np.ndarray:
    """The repainted tiles vote (centre weighted); only px within `band` px of a panel-to-panel border, inside the
    garment, change panel. A tile whose borders moved less than `min_shift` px on average is dropped: the image
    model's own placement wobbles 2-4 px, so a small move is its noise, a large one a seam the first map misplaced
    (on the 5 gold photos, tiles moving >= 6 px lowered the errors on every photo, 2-5 px ones mostly raised them)."""
    h, w = lab.shape
    votes = np.zeros((h, w, len(NAMES) + 1), np.float32)
    for (x0, y0, x1, y1), new in tiles:
        if min_shift > 0 and tile_shift(lab[y0:y1, x0:x1], new) < min_shift:
            continue
        wy = np.hanning(y1 - y0 + 2)[1:-1].astype(np.float32)
        wx = np.hanning(x1 - x0 + 2)[1:-1].astype(np.float32)
        wgt = np.outer(wy, wx)
        for i in np.unique(new):
            if i > 0:
                votes[y0:y1, x0:x1, i] += wgt * (new == i)
    near = cv2.distanceTransform((~inner_borders(lab)).astype(np.uint8), cv2.DIST_L2, 3) <= band
    voted = votes[..., 1:].sum(-1) > 0
    cand = np.argmax(votes[..., 1:], -1).astype(np.int32) + 1
    sel = near & voted & (lab > 0)
    out = lab.copy()
    out[sel] = cand[sel]
    return out


def png(img) -> bytes:
    buf = io.BytesIO()
    (img if isinstance(img, Image.Image) else Image.fromarray(img)).save(buf, "PNG", compress_level=1)
    return buf.getvalue()


