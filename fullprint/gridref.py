"""Step 3 from a reference picture: the image model (Codex, it only draws) dresses the white garment in the print
template's numbered squares; Claude reads where each label (F54, RS39, BO3, ...) sits on that picture and gives those
points; the code turns each label into its place on the template and bends the piece's grid smoothly through them.

The numbered squares are our own (printfile.numbered_design): label n of a part is the n-th square of its box, row by
row, NUMBER_CELL canvas px each, so a label is an exact template point."""
from __future__ import annotations

import math
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw

from fullprint import printfile

REF_FILE = "grid_ref.png"           # the reference picture, photo-sized
REF_TEMPLATE = "grid_ref_template.png"  # what the image model was shown: the cut pieces only
LABEL = re.compile(r"^(F|B|LS|RS|H|P|C|BO)(\d+)$")
PART_OF = {"F": "front", "B": "back", "LS": "lsleeve", "RS": "rsleeve", "H": "hood", "P": "pocket"}
BAND_PART = {"hem": "front", "cuffL": "lsleeve", "cuffR": "rsleeve"}
PART_NAMES = {"front": "front body F", "back": "back body B", "lsleeve": "left sleeve LS", "rsleeve": "right sleeve RS",
              "hood": "hood H", "pocket": "pocket P"}

REF_PROMPT = (
    "Image 1 is a photo of a person wearing a plain white {garment}. Image 2 is that garment's cut-and-sew print "
    "layout: the whole pattern pieces of the parts this photo shows ({pieces}; collar strip C, ribs / cuffs BO), "
    "printed with numbered squares. Edit image 1 only: keep the same size, person, "
    "pose, framing and background, and keep the garment exactly the same shape and outline. Make it look like the "
    "garment was sewn from exactly these printed pieces, each piece filling its own part of the garment edge to edge "
    "as cut: the front of the body shows the front piece F, its squares cut by the neckline, the shoulders and the "
    "hem seam exactly where image 2 cuts them (rows cut in half stay cut in half), the same number of squares across "
    "and down as in image 2; each sleeve piece is sewn into a tube round the arm, from the shoulder seam to the cuff, its "
    "two side edges joined in the underarm seam that runs down the inner side of the arm, next to the body: seen "
    "from the front only one half of the sleeve piece shows, between its red centre line and that underarm seam, "
    "the other half wraps round the back of the arm out of sight; the ribs show the BO squares, the collar shows the C squares. Each body and sleeve piece has one straight red "
    "line down its middle: on the body it is the centre front, from the middle of the neckline straight down to the "
    "middle of the hem; on each sleeve it is the sleeve's outer line, down the outside of the arm: shoulder top, "
    "outside of the elbow, outer side of the wrist, to the outer edge of the cuff (on an arm hanging at the side seen "
    "from the front: the arm's outline away from the body), not down the middle of the arm's front. Keep these red lines unbroken and exactly there (they follow the "
    "fabric's folds like the squares) and use them to place the pieces. Keep every number exactly as in image 2, no new or repeated numbers, the "
    "same square sizes relative to each piece. The squares bend with the folds, wrinkles and perspective of the "
    "fabric, with the photo's own light and shadows.")
GARMENT = {"tee": "t-shirt", "sweat": "sweatshirt", "hoodie": "hoodie"}

REF_BASE = "grid_ref_base.png"  # refine mode: the machine's print the image model was given to make real
REFINE_PROMPT = (
    "Image 1 is a photo of a person wearing a plain white {garment}. Image 2 is the same photo with the garment's "
    "all-over print already laid on it by a measuring machine: numbered squares, every piece cut exactly at its "
    "seams. The placement in image 2 is correct: every square, every number and every seam is where it must be. Edit "
    "image 2 only to make it look like a real photo of the printed garment: the squares follow the fabric's folds, "
    "wrinkles and creases with small local bends (a few pixels, never a whole row or column moved), the photo's own "
    "light, shading and shadows from image 1 on the print, the cloth texture. Do not move, resize, renumber, add or "
    "remove any square; keep each number readable and in its square; keep the seams (where squares stop and the next "
    "piece starts) exactly where they are; keep the garment's outline, the person, pose, framing and background "
    "exactly as in image 1; remove the green dashed lines (they are guides, not print).")


def refine_prompt(spec: dict, notes: str = "", lessons=()) -> str:
    """Refine mode: the image model is given the machine's print (correct geometry) and only makes it look real."""
    out = REFINE_PROMPT.format(garment=GARMENT.get(spec.get("kind"), "garment"))
    if lessons:
        out += LESSONS_HEAD + "\n".join(f"- {x}" for x in lessons)
    return out + (NOTES_HEAD + notes.strip() if notes and notes.strip() else "")


def flow_diff(base: np.ndarray, ref: np.ndarray, masks: dict) -> tuple[np.ndarray, dict]:
    """How far the image model moved the print: dense optical flow (DIS) from `base` (the machine's print) to `ref`
    (its picture), both photo-sized RGB, measured on each piece's pixels (masks {piece: bool HxW}). Returns (flow
    HxWx2 px, {piece: {median_px, p90_px, max_px, shift [dx, dy]}})."""
    g0 = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(g0, g1, None)
    mag = np.hypot(flow[..., 0], flow[..., 1])
    stats = {}
    for k, m in masks.items():
        if m is None or m.shape != mag.shape:
            continue
        on = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        if on.sum() < 50:
            continue
        v = mag[on]
        stats[k] = {"median_px": round(float(np.median(v)), 1), "p90_px": round(float(np.percentile(v, 90)), 1),
                    "max_px": round(float(v.max()), 1),
                    "shift": [round(float(np.median(flow[..., 0][on])), 1), round(float(np.median(flow[..., 1][on])), 1)]}
    return flow, stats


def flow_view(ref: np.ndarray, flow: np.ndarray, garment: np.ndarray, step: int = 24, hi: float = 30.0) -> np.ndarray:
    """The reference with the flow drawn: tint = how far (green 0 -> red >= `hi` px), arrows every `step` px."""
    out = ref.copy()
    mag = np.hypot(flow[..., 0], flow[..., 1])
    t = np.clip(mag / hi, 0, 1)
    col = np.stack([255 * t, 255 * (1 - t), np.zeros_like(t)], -1)
    out[garment] = (0.55 * out[garment] + 0.45 * col[garment]).astype(np.uint8)
    for y in range(step // 2, out.shape[0], step):
        for x in range(step // 2, out.shape[1], step):
            if garment[y, x] and mag[y, x] > 2:
                dx, dy = flow[y, x]
                cv2.arrowedLine(out, (x, y), (int(x + dx), int(y + dy)), (0, 0, 0), 1, tipLength=0.3)
    return out


CENTRE_LINE_PARTS = ("front", "back", "lsleeve", "rsleeve")
CENTRE_LINE_COLOR = (230, 20, 20)
CENTRE_LINE_PX = 14  # canvas px (thin: the labels under it stay readable)


SEEN_PARTS = {"F": "front", "B": "back", "L": "lsleeve", "R": "rsleeve", "hood": "hood", "pocket": "pocket"}


def cut_template(spec: dict, numbered: Image.Image, pieces: list[str] | None = None) -> Image.Image:
    """The numbered design of the parts the photo shows, each whole inside its cut line (the image model printed the
    whole square box, cut-away parts too, when shown the full sheet): the sleeves whole (the image model wraps them
    round the arm itself; cut to their visible half they came out squeezed), the collar and hem rib of the front;
    parts the photo does not show (the back of a front view) left out. `pieces`: the photo's pieces (default: all)."""
    k = numbered.width / spec["canvas"][0]
    seen = {SEEN_PARTS[printfile._base(p)] for p in pieces if printfile._base(p) in SEEN_PARTS} if pieces else None
    bases = {printfile._base(p) for p in pieces} if pieces else None
    tiles = []
    order = [n for n in ("rsleeve", "front", "back", "lsleeve", "hood", "pocket") if n in spec["pieces"]]
    for name in order:
        p = spec["pieces"][name]
        if seen is not None and name not in seen:
            continue
        pm = Image.new("L", numbered.size, 0)
        d = ImageDraw.Draw(pm)
        if p.get("polygon"):
            d.polygon([(x * k, y * k) for x, y in p["polygon"]], fill=255)
        for sub in ("collar", "band"):
            b = p.get(sub)
            want = bases is None or (sub == "collar" and "collar" in bases) or \
                (sub == "band" and ("hem" in bases if name in ("front", "back") else "cuff" in bases))
            if b and want:
                d.rectangle([b[0] * k, b[1] * k, (b[0] + b[2]) * k, (b[1] + b[3]) * k], fill=255)
        bb = pm.getbbox()
        if bb:
            img = numbered.convert("RGB")
            if name in CENTRE_LINE_PARTS:  # a straight red centre line (centre front / the sleeve's middle) to align by
                ol = p.get("outline") or [bb[0] / k, bb[1] / k, (bb[2] - bb[0]) / k, (bb[3] - bb[1]) / k]
                cx = (ol[0] + ol[2] / 2) * k
                ImageDraw.Draw(img).line([(cx, 0), (cx, numbered.height)], fill=CENTRE_LINE_COLOR,
                                         width=max(3, round(CENTRE_LINE_PX * k)))
            tiles.append(Image.composite(img, Image.new("RGB", numbered.size, "white"), pm).crop(bb))
    if not tiles:
        raise ValueError("no part of the print template to show")
    gap = max(8, tiles[0].height // 30)  # side by side, bottoms aligned (the ribs in one line), nothing between
    W, H = sum(t.width for t in tiles) + gap * (len(tiles) - 1), max(t.height for t in tiles)
    out = Image.new("RGB", (W, H), "white")
    x = 0
    for t in tiles:
        out.paste(t, (x, H - t.height))
        x += t.width + gap
    out.thumbnail((2048, 2048))
    return out


NOTES_FILE = "grid_ref_prompt.json"  # step A's notes on this photo (pose, view, what to watch), added to the prompt
NOTES_HEAD = "\n\nAbout this photo (follow this exactly, it overrides the general rules above where they differ):\n"


LESSONS_HEAD = "\n\nMistakes earlier pictures made, do not repeat them:\n"


def prompt(spec: dict, pieces: list[str] | None = None, notes: str = "", lessons=()) -> str:
    """The image model's prompt: the general rules, the `lessons` earlier pictures taught (every template), plus
    `notes` - what an agent read on this photo (step A of the skill fullprint-grid-reference: each arm's pose, where
    its outer line runs, what is hidden, what went wrong)."""
    out = base_prompt(spec, pieces)
    if lessons:
        out += LESSONS_HEAD + "\n".join(f"- {x}" for x in lessons)
    return out + (NOTES_HEAD + notes.strip() if notes and notes.strip() else "")


def base_prompt(spec: dict, pieces: list[str] | None = None) -> str:
    seen = {SEEN_PARTS[printfile._base(p)] for p in pieces if printfile._base(p) in SEEN_PARTS} if pieces else None
    parts = [n for n in ("rsleeve", "front", "back", "lsleeve", "hood", "pocket") if n in spec["pieces"]
             and (seen is None or n in seen)]
    return REF_PROMPT.format(garment=GARMENT.get(spec.get("kind"), "garment"),
                             pieces=", ".join(PART_NAMES[n] for n in parts))


def label_box(spec: dict, prefix: str, piece: str):
    """The canvas box whose squares carry `prefix` labels, for a photo piece (C: its collar, BO: its rib)."""
    P = spec["pieces"]
    b = printfile._base(piece)
    if prefix == "C":
        return ((P.get("front") or {}).get("collar") or (P.get("back") or {}).get("collar"))
    if prefix == "BO":
        part = BAND_PART.get(piece) or ("front" if b == "hem" else "lsleeve" if piece.endswith("L") else "rsleeve")
        return (P.get(part) or {}).get("band")
    part = P.get(PART_OF[prefix])
    return part["box"] if part else None


def label_point(spec: dict, label: str, piece: str, cell: int = printfile.NUMBER_CELL):
    """Canvas px of a label's square centre (as numbered_design draws it), or None."""
    m = LABEL.match(label.strip().upper())
    if not m:
        return None
    box = label_box(spec, m.group(1), piece)
    if not box:
        return None
    x, y, w, h = box
    cols, rows = math.ceil(w / cell), math.ceil(h / cell)
    n = int(m.group(2)) - 1
    i, j = n % cols, n // cols
    if n < 0 or j >= rows:
        return None
    x0, y0 = x + i * cell, y + j * cell
    return ((x0 + min(x0 + cell, x + w)) / 2, (y0 + min(y0 + cell, y + h)) / 2)


def piece_labels(spec: dict, piece: str, crop) -> list[tuple[str, float, float]]:
    """(label, s, t) of every square whose centre lies in the piece's crop (s, t: crop fractions)."""
    b = printfile._base(piece)
    pre = {"F": ["F"], "B": ["B"], "L": ["LS"], "R": ["RS"], "hood": ["H"], "pocket": ["P"], "collar": ["C"],
           "hem": ["BO"], "cuff": ["BO"]}.get(b, [])
    cx, cy, cw, ch = crop
    out = []
    for p in pre:
        box = label_box(spec, p, piece)
        if not box:
            continue
        n = math.ceil(box[2] / printfile.NUMBER_CELL) * math.ceil(box[3] / printfile.NUMBER_CELL)
        for k in range(1, n + 1):
            X, Y = label_point(spec, f"{p}{k}", piece)
            s, t = (X - cx) / cw, (Y - cy) / ch
            if -0.02 <= s <= 1.02 and -0.02 <= t <= 1.02:
                out.append((f"{p}{k}", s, t))
    return out


def lattice_eval(points, cols: int, rows: int, st: np.ndarray) -> np.ndarray:
    """Photo px of template fractions `st` (n, 2) through the lattice (bilinear in each cell)."""
    P = np.asarray(points, float).reshape(rows + 1, cols + 1, 2)
    st = np.clip(np.asarray(st, float), 0, 1)
    u, v = st[:, 0] * cols, st[:, 1] * rows
    i, j = np.minimum(u.astype(int), cols - 1), np.minimum(v.astype(int), rows - 1)
    fu, fv = (u - i)[:, None], (v - j)[:, None]
    return (P[j, i] * (1 - fu) * (1 - fv) + P[j, i + 1] * fu * (1 - fv) + P[j + 1, i] * (1 - fu) * fv
            + P[j + 1, i + 1] * fu * fv)


def _smooth_at(at: np.ndarray, src: np.ndarray, vals: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """`vals` given at `src` (n, 2) averaged at `at` with a gaussian of `sigma` (per axis)."""
    w = np.exp(-0.5 * (((at[:, None] - src[None]) / sigma) ** 2).sum(-1))
    return (w @ vals) / np.maximum(w.sum(1, keepdims=True), 1e-9)


def fit(points, cols: int, rows: int, crop, spec: dict, piece: str, labels: list[dict],
        dense: tuple[int, int] | None = None, sigma_cells: float = 0.8, max_dev: float = 25.0,
        local: bool = True, vis=1.0, trend_cells: float = 2.0, max_bend: float = 15.0, pin_edges: bool = False,
        edge_cells: float = 1.5, edge_dist=None) -> dict:
    """The grid bent through the labels read on the reference: {cols, rows, points, used, dropped, unknown}.
    Each label's square centre on the template -> where the grid puts it now -> where the reference shows it; the
    moves are interpolated over the lattice (thin-plate through the labels), fading to no move away from them. A label
    whose move disagrees with its neighbours' by more than `max_dev` px is dropped (misread, or repeated by the image
    model).

    local (default): only the bending at the scale of a fold is taken. The image model does not keep the template's
    geometry (on b9b8 it drew the rows the shoulder and hem seams cut in half whole, squeezing the rows unevenly), so
    the moves' smooth trend (gaussian of `trend_cells` squares) is left out, each bend is capped at `max_bend` px and
    fades to nothing at the piece's visible edge (`vis`: the visible middle fraction across, a sleeve 0.5): the grid's
    place and its seams stay where the seam fit put them.

    pin_edges (with local=False): the whole move is taken inside (the reference's look: rows, squares where it shows
    them), fading to none within `edge_cells` squares of the visible edge - the seams stay where they were measured.
    `edge_dist`: f(photo points) -> px inside the piece's own edge (0 outside): the fade then follows the piece's real
    outline (a body's side seam and armholes lie inside its box), not the box."""
    cx, cy, cw, ch = crop
    st, dst, names, unknown = [], [], [], []
    for lb in labels:
        p = label_point(spec, str(lb.get("label", "")), piece)
        if p is None:
            unknown.append(lb.get("label"))
            continue
        s, t = (p[0] - cx) / cw, (p[1] - cy) / ch
        if not (-0.05 <= s <= 1.05 and -0.05 <= t <= 1.05):
            unknown.append(lb.get("label"))
            continue
        st.append((s, t))
        dst.append((float(lb["x"]), float(lb["y"])))
        names.append(str(lb["label"]).upper())
    if not st:
        raise ValueError("no label of this piece: give labels like F54 (front), LS40, RS39, C2, BO3 with x, y")
    if local and len(st) < 6:
        raise ValueError(f"local needs at least 6 labels spread over the piece ({len(st)} given)")
    st, dst = np.array(st), np.array(dst)
    cell = np.array([printfile.NUMBER_CELL / cw, printfile.NUMBER_CELL / ch])
    move = dst - lattice_eval(points, cols, rows, st)
    keep = np.ones(len(st), bool)

    def split(k):  # (trend, bend) of every label from the kept ones
        if not local:
            return np.zeros_like(move), move.copy()
        tr = _smooth_at(st, st[k], move[k], cell * trend_cells)
        return tr, move - tr
    trend, bend = split(keep)
    if len(st) >= 4:  # each bend against its 4 nearest neighbours' median
        d = np.hypot(*((st[:, None] - st[None]) / cell).transpose(2, 0, 1))
        for i in range(len(st)):
            nb = np.argsort(d[i])[1:5]
            if np.hypot(*(bend[i] - np.median(bend[nb], 0))) > max_dev:
                keep[i] = False
        trend, bend = split(keep)
    if local:
        n = np.hypot(*bend.T)[:, None]
        bend = bend * np.minimum(1, max_bend / np.maximum(n, 1e-9))
    nc, nr = dense or (cols, rows)
    s, t = np.meshgrid(np.linspace(0, 1, nc + 1), np.linspace(0, 1, nr + 1))
    q = np.stack([s.ravel(), t.ravel()], 1)
    base = lattice_eval(points, cols, rows, q)
    k_st, k_mv = st[keep], bend[keep]
    if len(k_st):
        dd = ((q[:, None] - k_st[None]) / (cell * sigma_cells)) ** 2
        tot = np.exp(-0.5 * dd.sum(-1)).sum(1, keepdims=True)  # how near the labels a node is
        mv = None
        if len(k_st) >= 4:  # through the labels (thin-plate, lightly smoothed), in square units
            from scipy.interpolate import RBFInterpolator
            try:
                mv = RBFInterpolator(k_st / cell, k_mv, kernel="thin_plate_spline", smoothing=0.5)(q / cell)
            except (np.linalg.LinAlgError, ValueError):  # labels on one line (a band's single row): no plane
                mv = None
        if mv is None:
            mv = _smooth_at(q, k_st, k_mv, cell * sigma_cells)
        fade = np.clip(tot / 0.3, 0, 1)  # no move far from every label
        if local or pin_edges:  # and none at the visible edge: the seams stay
            lo, hi = printfile.span(vis)
            ec = 1.0 if local else edge_cells
            fs = np.clip(np.minimum(q[:, 0] - lo, hi - q[:, 0]) / (cell[0] * ec), 0, 1)
            ft = np.clip(np.minimum(q[:, 1], 1 - q[:, 1]) / (cell[1] * ec), 0, 1)
            if pin_edges and not local:
                fade = np.ones_like(fade)  # the labels' plane goes on to the edge band, not faded by distance
                if edge_dist is not None:  # by the piece's real outline in the photo
                    cpx = float(np.mean(np.hypot(*(lattice_eval(points, cols, rows, np.array([[0.5, 0.5]]) + cell)
                                                   - lattice_eval(points, cols, rows, np.array([[0.5, 0.5]]))).T)))
                    cpx = cpx / np.sqrt(2)
                    d = np.asarray(edge_dist(base), np.float64)
                    fs = np.clip(d / max(cpx * edge_cells, 1e-6), 0, 1)
                    ft = np.ones_like(fs)
            fade = fade * (fs * ft)[:, None]
            if local and len(k_mv):
                mv = mv * np.minimum(1, max_bend / np.maximum(np.hypot(*mv.T), 1e-9))[:, None]
        new = base + mv * fade
    else:
        new = base
    res = np.hypot(*(lattice_eval(new, nc, nr, st) - (dst - trend)).T)
    used = [{"label": n, "bend_px": round(float(np.hypot(*b)), 1), "left_px": round(float(r), 1)}
            for n, b, r, k in zip(names, bend, res, keep) if k]
    dropped = [{"label": n, "bend_px": round(float(np.hypot(*b)), 1)} for n, b, k in zip(names, bend, keep) if not k]
    info = {"trend_left_out_px": round(float(np.median(np.hypot(*trend.T))), 1)} if local else {}
    return {"cols": nc, "rows": nr, "points": new, "used": used, "dropped": dropped, "unknown": unknown, **info}


def view(ref: np.ndarray, mock: np.ndarray, box, marks: list[tuple[str, float, float]], scale: float = 1.0) -> Image.Image:
    """[reference | current mockup] of a photo box, side by side, each with a ruler in photo px. On the mockup the
    labels' current places are dotted (red) so a label read on the reference can be compared."""
    from fullprint.pixels import RULER, _font
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    W, H = int((x1 - x0) * scale), int((y1 - y0) * scale)
    panels = []
    for k, src in enumerate((ref, mock)):
        im = Image.fromarray(src[y0:y1, x0:x1]).resize((W, H), Image.LANCZOS)
        out = Image.new("RGB", (W + RULER, H + RULER), (245, 245, 245))
        out.paste(im, (RULER, RULER))
        d = ImageDraw.Draw(out)
        f = _font(11)
        step = next(s for s in (5, 10, 20, 25, 50, 100, 200, 250, 500) if s * scale >= 46)
        for x in range(-(-x0 // step) * step, x1 + 1, step):
            X = RULER + int(round((x - x0) * scale))
            d.line([(X, RULER - 6), (X, RULER)], fill=(0, 0, 0))
            d.text((X + 2, 4), str(x), fill=(0, 0, 0), font=f)
        for y in range(-(-y0 // step) * step, y1 + 1, step):
            Y = RULER + int(round((y - y0) * scale))
            d.line([(RULER - 6, Y), (RULER, Y)], fill=(0, 0, 0))
            d.text((1, Y + 1), str(y), fill=(0, 0, 0), font=f)
        d.text((RULER + 4, RULER + 4), "REFERENCE (image model)" if k == 0 else "NOW (current grid)",
               fill=(200, 0, 0), font=_font(14))
        if k == 1:
            for name, x, y in marks:
                if x0 <= x < x1 and y0 <= y < y1:
                    X, Y = RULER + (x - x0) * scale, RULER + (y - y0) * scale
                    d.ellipse([X - 3, Y - 3, X + 3, Y + 3], fill=(230, 0, 0))
        panels.append(out)
    both = Image.new("RGB", (panels[0].width * 2 + 8, panels[0].height), (255, 255, 255))
    both.paste(panels[0], (0, 0))
    both.paste(panels[1], (panels[0].width + 8, 0))
    return both
