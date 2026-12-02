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
                  "off_edge": (255, 140, 0), "skin_in": (0, 255, 0)}


def defect_maps(photo: np.ndarray, lab: np.ndarray, garment: np.ndarray,
                white: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The px of each defect kind (see issues)."""
    h, w = lab.shape
    _, defects = quality.measure_template(photo, lab, garment)
    maps = {k_: defects[k_] for k_ in ("fringe", "uncovered", "bleed") if k_ in defects}
    jag = np.zeros((h, w), bool)
    for v in np.unique(lab):
        m = (lab == v).astype(np.float32)
        if m.sum() < 50:
            continue
        sm = cv2.GaussianBlur(m, (0, 0), 1.5) > 0.5
        jag |= sm ^ (m > 0.5)
    maps["jagged"] = jag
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
    if white is not None:  # a white tee in warm light passes the skin rule; its white version does not
        sk &= skin(white)
    maps["skin_in"] = (lab > 0) & sk & (cv2.erode((lab > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    return maps


def issues(photo: np.ndarray, lab: np.ndarray, garment: np.ndarray, k: int = 12, half: int = 48,
           white: np.ndarray | None = None) -> list[dict]:
    """Where the map looks wrong, worst first: [{box, kinds: {kind: px}, score}]. Kinds:
    fringe / uncovered / bleed (fullprint/steps/edges: cloth left out, wall or skin coloured over), jagged (any border
    off its own smoothed line: staircases and spurs, panel borders included), off_edge (a border with no edge in the
    photo under it but a strong one within 2-8 px: misplaced), skin_in (skin px labelled garment)."""
    h, w = lab.shape
    maps = defect_maps(photo, lab, garment, white)
    weight = {"fringe": 2, "uncovered": 2, "bleed": 2, "jagged": 1, "off_edge": 1.5, "skin_in": 2}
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


