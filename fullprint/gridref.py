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
    "layout: the whole pattern pieces of the parts this photo shows ({pieces}{bands}), "
    "printed with numbered squares. Edit image 1 only: keep the same size, person, "
    "pose, framing and background, and keep the garment exactly the same shape and outline. Make it look like the "
    "garment was sewn from exactly these printed pieces, each piece filling its own part of the garment edge to edge "
    "as cut: {body_seen}, its squares cut by the neckline, the shoulders and the "
    "hem seam exactly where image 2 cuts them (rows cut in half stay cut in half), the same number of squares across "
    "and down as in image 2; each sleeve piece is sewn into a tube round the arm, from the shoulder seam to the cuff, its "
    "two side edges joined in the underarm seam that runs down the inner side of the arm, next to the body: "
    "{sleeve_seen}{band_text}. Each body and sleeve piece has one straight red "
    "line down its middle: on the body it is the {centre}, from the middle of the neckline straight down to the "
    "middle of the hem; on each sleeve it is the sleeve's outer line, down the outside of the arm: shoulder top, "
    "outside of the elbow, outer side of the wrist, to the outer edge of the cuff ({outer_hint}). Keep these red lines unbroken and exactly there (they follow the "
    "fabric's folds like the squares) and use them to place the pieces. Keep every number exactly as in image 2, no new or repeated numbers, the "
    "same square sizes relative to each piece. The squares bend with the folds, wrinkles and perspective of the "
    "fabric, with the photo's own light and shadows.")
GARMENT = {"tee": "t-shirt", "sweat": "sweatshirt", "hoodie": "hoodie"}
# what the body / sleeves show by the photo's view (the back of the garment has its own piece B and the sleeves'
# other half; a side or 3/4 view: the agent's notes say which arm turns how, sleeve_view sets the half)
VIEW_TEXT = {
    "front": dict(
        body_seen="the front of the body shows the front piece F",
        centre="centre front",
        sleeve_seen="seen from the front only one half of the sleeve piece shows, between its red centre line and that "
                    "underarm seam, the other half wraps round the back of the arm out of sight",
        outer_hint="on an arm hanging at the side seen from the front: the arm's outline away from the body; not down "
                   "the middle of the arm's front"),
    "back": dict(
        body_seen="the back of the body shows the back piece B (the back neckline is shallow and high, a short "
                  "curve under the collar)",
        centre="centre back",
        sleeve_seen="seen from the back only the other half of the sleeve piece shows, between its red centre line "
                    "and the underarm seam, the half that faces the front is out of sight",
        outer_hint="on an arm hanging at the side seen from the back: the arm's outline away from the body; not down "
                   "the middle of the arm's back"),
    "side": dict(
        body_seen="the body shows the piece(s) of its side that faces the camera (F in front, B behind), the side "
                  "seam between them",
        centre="centre front (or centre back)",
        sleeve_seen="the sleeve turned towards the camera shows the middle of the sleeve piece round its red line, "
                    "both sides of it, up to the underarm seam on each side as far as the arm shows",
        outer_hint="the arm's outer side faces the camera: the red line runs down the middle of that arm as seen"),
}


def photo_view(pieces=None) -> str:
    """front | back from the photo's pieces: the back body B without the front F is a back view (a side view is
    told in the notes; its sleeves by sleeve_view)."""
    bases = {printfile._base(p) for p in pieces or ()}
    return "back" if "B" in bases and "F" not in bases else "front"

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


FACTS_HEAD = ("\n\nLayout facts measured on image 2 (keep them exactly; if the photo's neck-to-armpit distance is "
              "longer than these rows, make those rows taller - never move the neckline or the armpit to keep the "
              "squares even):\n")


def _label(prefix: str, cols: int, i: int, j: int) -> str:
    return f"{prefix}{j * cols + i + 1}"


def layout_facts(spec: dict, part: str, hem_in_frame: bool = True) -> list[str]:
    """Where the body piece's outline cuts its numbered squares, measured on the template (the facts the image model
    gets wrong when left to guess): which square the neckline's lowest point cuts and how deep, what is left of the
    shoulder-row squares beside the neck, and on which row line each armhole seam ends. `hem_in_frame` False (the
    photo's frame cuts the body above its hem): the last row is not stretched down to a hem the photo does not show."""
    P = (spec.get("pieces") or {}).get(part) or {}
    poly, box = P.get("polygon"), P.get("box")
    prefix = printfile.NUMBER_PREFIX.get(part)
    if not poly or not box or not prefix:
        return []
    cell, k = printfile.NUMBER_CELL, 10  # raster at 1/10 canvas px
    bx, by, bw, bh = box
    cols, rows = math.ceil(bw / cell), math.ceil(bh / cell)
    W, H = math.ceil(bw / k), math.ceil(bh / k)
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([((x - bx) / k, (y - by) / k) for x, y in poly], fill=1)
    m = np.asarray(im, bool)
    filled = m.any(0)
    if not filled.any():
        return []
    top = np.where(filled, m.argmax(0), H)
    xs = np.nonzero(filled)[0]
    x0, x1 = xs.min(), xs.max()
    mid = slice(int(x0 + 0.3 * (x1 - x0)), int(x0 + 0.7 * (x1 - x0)) + 1)
    xn = mid.start + int(np.argmax(top[mid]))
    yn = top[xn] * k  # the neckline's lowest point, box px
    out = []
    jn, i_n = int(yn // cell), int(xn * k // cell)
    cut = (yn - jn * cell) / cell
    if jn < rows and cut > 0.05:
        out.append(f"The neckline's lowest point cuts the top {round(cut * 100 / 5) * 5}% off "
                   f"{_label(prefix, cols, i_n, jn)}; nothing of the squares above it shows at the centre.")
    # what the outline leaves of each square in the rows down to the neck's lowest one
    c = cell // k
    for j in range(0, jn + 1):
        f = np.array([m[j * c:(j + 1) * c, i * c:(i + 1) * c].sum() / max(1, min(c, W - i * c) * min(c, H - j * c))
                      for i in range(cols)])
        present = np.nonzero(f >= 0.03)[0]
        if not len(present) or f.max() < 0.3:
            continue
        lo, hi = present.min(), present.max()
        bits = []
        for i in range(lo, hi + 1):
            if j == jn and i == i_n:
                continue
            lab = _label(prefix, cols, i, j)
            if f[i] < 0.03:
                bits.append(f"{lab} not at all")
            elif f[i] < 0.3:
                bits.append(f"{lab} only a small corner")
            elif f[i] < 0.9:
                bits.append(f"{lab} about {round(f[i] * 10) * 10}%")
        if bits:
            out.append(f"In the row {_label(prefix, cols, lo, j)}..{_label(prefix, cols, hi, j)} the outline leaves "
                       + ", ".join(bits) + "; the others whole.")
    # armhole: each side's outline comes in to the side seam; it ends where the outline's x stops moving in
    for side, name in ((0, "image 2's left"), (1, "image 2's right")):
        edge = np.where(m.any(1), m.argmax(1), W) if side == 0 else np.where(m.any(1), W - 1 - m[:, ::-1].argmax(1), -1)
        rows_ok = np.nonzero(m.any(1))[0]
        if len(rows_ok) < 10:
            continue
        low = edge[rows_ok[len(rows_ok) // 2]:rows_ok[int(len(rows_ok) * 0.85)]]
        seam = np.median(low[(low >= 0) & (low < W)])
        upper = rows_ok[: max(1, int(len(rows_ok) * 0.6))]  # the hem's corners are not an armhole
        far = np.abs(edge[upper] - seam) > 2  # still on the armhole curve (or the shoulder)
        if not far.any():
            continue
        ya = upper[np.nonzero(far)[0].max()] * k + k  # armpit, box px
        ja = ya / cell
        r = int(round(ja))
        whole = [i for i in range(cols) if m[min(H - 1, r * c + c // 2), i * c:(i + 1) * c].all()]
        if not whole or abs(ja - r) > 0.35:
            r0 = min(rows - 1, int(ja))
            inside = [i for i in range(cols) if m[min(H - 1, r0 * c + c // 2), i * c:(i + 1) * c].any()]
            span = f"{_label(prefix, cols, inside[0], r0)}..{_label(prefix, cols, inside[-1], r0)}" if inside \
                else f"{r0 + 1}"
            out.append(f"The armhole seam on {name} ends (the armpit) {round((ja - int(ja)) * 100 / 5) * 5}% down "
                       f"the row {span}.")
            continue
        a, b = _label(prefix, cols, whole[0], r), _label(prefix, cols, whole[-1], r)
        out.append(f"The armhole seam on {name} ends (the armpit) on the line just above row {a}..{b}.")
    rows_between = None
    try:
        rows_between = (ya - yn) / cell
    except NameError:
        pass
    if rows_between:
        out.append(f"From the neckline's lowest point down to the armpits is {rows_between:.2f} rows of squares.")
    # the hem: the body's last row (the rib below is another piece; the image model has drawn an extra row there)
    yb = _body_bottom(P, m, k, by)
    jb = int(min(yb, rows * cell - 1) // cell)
    fb = (yb - jb * cell) / cell
    # the row's own band down to the hem (its middle line can lie below a hem that is not quite straight: the tee's
    # lowest point alone, "F125..F125", gen0015)
    y0b = min(H - 1, max(0, int(jb * cell / k)))
    y1b = min(H, max(y0b + 1, int(yb / k)))
    inside = [i for i in range(cols) if m[y0b:y1b, i * c:(i + 1) * c].any()]
    if inside and jb > 0:
        span = f"{_label(prefix, cols, inside[0], jb)}..{_label(prefix, cols, inside[-1], jb)}"
        what = "whole" if fb > 0.9 else f"only its top {round(fb * 100 / 5) * 5}%"
        if hem_in_frame:
            out.append(f"The body's last row is {span}: the hem seam leaves {what}; no row of the body is below it "
                       "(the hem rib's BO squares follow), so the rows above must stretch to reach the hem.")
        else:  # gen0020: "stretch to reach the hem" pulled the hem row into a photo whose frame cuts the body above it
            out.append(f"The body's last row is {span}, but on this photo the picture's bottom edge cuts the body "
                       "above its hem: keep every row as tall as the rows above it and let the rows run out of the "
                       "picture; do not squeeze rows in, and do not draw the hem or its last row inside the picture.")
    return out


def hem_in_frame(lab: np.ndarray) -> bool:
    """Whether the photo shows the body's hem seam: False when a body piece (F / B) itself reaches the picture's
    bottom edge (the frame cuts the garment above the hem). A hem band cut by the bottom edge still shows the seam
    between it and the body (gen0021, gen0029, gen0035: the band's free edge out of frame, the body's last row in it;
    "run out of the picture" was a false fact there). `lab` the panel map (labels.png)."""
    from fullprint.layers import NAMES
    vals = [i + 1 for i, n in enumerate(NAMES) if n in ("F", "B")]
    bottom = lab[-3:]
    return not bool(np.isin(bottom, vals).sum() >= 0.02 * lab.shape[1])


def _body_bottom(P: dict, m: np.ndarray, k: int, by: float) -> float:
    """Box px (from the piece box's top) where the body / sleeve fabric ends: the top of its rib band when the
    template has one (the piece's polygon runs on over the band), else the polygon's bottom."""
    band = P.get("band")
    if band:
        return float(band[1] - by)
    ys = np.nonzero(m.any(1))[0]
    return float((ys.max() + 1) * k) if len(ys) else 0.0


def sleeve_facts(spec: dict, part: str, visible: tuple[float, float] | None = None) -> list[str]:
    """How tall the sleeve is in rows of squares, shoulder top to hem, and which rows (the image model has drawn a
    2-row sleeve 3 rows tall); with `visible` (lo, hi across the flat piece, printfile.visible_span) which of its
    columns the photo shows."""
    P = (spec.get("pieces") or {}).get(part) or {}
    poly, box = P.get("polygon"), P.get("box")
    prefix = printfile.NUMBER_PREFIX.get(part)
    if not poly or not box or not prefix:
        return []
    cell, k = printfile.NUMBER_CELL, 10
    bx, by, bw, bh = box
    cols, rows = math.ceil(bw / cell), math.ceil(bh / cell)
    W, H = math.ceil(bw / k), math.ceil(bh / k)
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([((x - bx) / k, (y - by) / k) for x, y in poly], fill=1)
    m = np.asarray(im, bool).copy()
    if P.get("band"):  # the polygon runs on over the cuff band (another piece): the sleeve ends at the band's top
        m[max(0, int(round((P["band"][1] - by) / k))):] = False
    ys, xs = np.nonzero(m)
    if not len(ys):
        return []
    c = cell // k
    # the height at the sleeve's middle (its centre line), where the red line runs from shoulder top to hem
    xc = int(np.median(xs))
    col = np.nonzero(m[:, xc])[0]
    top, bot = col.min() * k, (col.max() + 1) * k
    tall = (bot - top) / cell
    parts = []
    for j in range(int(top // cell), int(math.ceil(bot / cell))):
        a, b = max(top, j * cell), min(bot, (j + 1) * cell)
        f = (b - a) / cell
        inside = [i for i in range(cols) if m[min(H - 1, int((a + b) / 2 / k)), i * c:(i + 1) * c].any()]
        if not inside or f < 0.05:
            continue
        span = f"{_label(prefix, cols, inside[0], j)}..{_label(prefix, cols, inside[-1], j)}"
        parts.append(f"{span} whole" if f > 0.9 else f"a {round(f * 100 / 5) * 5}% strip of {span}")
    name = PART_NAMES.get(part, part)
    # its width across, at mid height: a front or back view shows half of it (red line to underarm seam)
    ym = int((top + bot) / 2 / k)
    row = np.nonzero(m[min(H - 1, ym)])[0]
    wide = (row.max() + 1 - row.min()) * k / cell if len(row) else 0
    out = [f"The {name} is {tall:.1f} rows of squares tall from the shoulder top to the hem (along its red "
           f"line): " + ", then ".join(parts) + ". Draw no more rows on it than that, whatever the sleeve's size "
           "on the photo: make the squares taller instead."]
    if wide >= 1:
        out.append(f"The {name} is {wide:.1f} squares wide around the arm at mid height; a front or back view "
                   f"shows only half of that, about {wide / 2:.1f} squares across the visible arm, each as big as "
                   "the body's squares.")
    if visible is not None and len(row):
        # which columns that half is (rounds 18, 20, 21: the image model drew the hidden half of a sleeve, columns
        # reversed, "RS30/31 where RS32..RS34 show"): name them, row by row
        lo, hi = visible
        x0, x1 = row.min(), row.max() + 1
        shown = [i for i in range(cols) if lo - 0.05 <= ((i + 0.5) * c - x0) / max(1, x1 - x0) <= hi + 0.05]
        line_first = abs(lo - 0.5) <= abs(hi - 0.5)  # the red line (the piece's middle) at the span's lo end
        rows_seen, outer = [], []
        for j in range(int(top // cell), int(math.ceil(bot / cell))):
            yj = min(H - 1, int((max(top, j * cell) + min(bot, (j + 1) * cell)) / 2 / k))
            have = [i for i in shown if m[yj, i * c:(i + 1) * c].any()]
            if have:
                rows_seen.append(f"{_label(prefix, cols, have[0], j)}..{_label(prefix, cols, have[-1], j)}")
                outer.append(_label(prefix, cols, have[0] if line_first else have[-1], j))
        if rows_seen:
            out.append(f"On this photo the {name} shows only these columns: " + ", ".join(rows_seen) + f". "
                       f"{', '.join(outer)} lie on its red line, the arm's outer edge; the other end of each row "
                       "is at the underarm seam by the body. The other columns are on the hidden side of the arm: "
                       "never draw them.")
    return out


def facts(spec: dict, pieces: list[str] | None = None, view: str | None = None,
          hem_in_frame: bool = True, spans: dict | None = None) -> list[str]:
    """layout_facts of the body piece the photo shows (front, or back on a back view) and sleeve_facts of the
    sleeves it shows (`spans` {L / R: (lo, hi)}: each sleeve's visible part, printfile.visible_span; default the
    view's)."""
    v = view or photo_view(pieces)
    has = {printfile._base(p) for p in pieces} if pieces else {"F", "B", "L", "R"}
    part = "back" if (v == "back" or ("B" in has and "F" not in has)) else "front"
    out = layout_facts(spec, part, hem_in_frame)
    for p, sl in (("R", "rsleeve"), ("L", "lsleeve")):
        if p in has:
            vis = (spans or {}).get(p) or printfile.sleeve_span(
                p, printfile.SLEEVE_TURNS.get(v or "front", 0.0))
            out += sleeve_facts(spec, sl, vis)
    return out


def prompt(spec: dict, pieces: list[str] | None = None, notes: str = "", lessons=(), view: str | None = None,
           hem_in_frame: bool = True, spans: dict | None = None) -> str:
    """The image model's prompt: the general rules, the `lessons` earlier pictures taught (every template), plus
    `notes` - what an agent read on this photo (step A of the skill fullprint-grid-reference: each arm's pose, where
    its outer line runs, what is hidden, what went wrong)."""
    out = base_prompt(spec, pieces, view)
    fs = facts(spec, pieces, view, hem_in_frame, spans)
    if fs:
        out += FACTS_HEAD + "\n".join(f"- {x}" for x in fs)
    if lessons:
        out += LESSONS_HEAD + "\n".join(f"- {x}" for x in lessons)
    return out + (NOTES_HEAD + notes.strip() if notes and notes.strip() else "")


def base_prompt(spec: dict, pieces: list[str] | None = None, view: str | None = None) -> str:
    seen = {SEEN_PARTS[printfile._base(p)] for p in pieces if printfile._base(p) in SEEN_PARTS} if pieces else None
    parts = [n for n in ("rsleeve", "front", "back", "lsleeve", "hood", "pocket") if n in spec["pieces"]
             and (seen is None or n in seen)]
    # only the bands the photo has: a hoodie has no collar strip - told there was one, the image model drew a C
    # square at the hood's V (69f8)
    bases = {printfile._base(p) for p in pieces} if pieces else {"collar", "cuff", "hem"}
    names, texts = [], []
    if "collar" in bases:
        names.append("collar strip C")
        texts.append("the collar shows the C squares")
    if bases & {"cuff", "hem"}:
        names.append("ribs / cuffs BO")
        texts.insert(0, "the ribs show the BO squares")
    if "collar" not in bases and "hood" in bases:
        texts.append("there is no collar strip: the hood meets the body at the neckline")
    return REF_PROMPT.format(garment=GARMENT.get(spec.get("kind"), "garment"),
                             pieces=", ".join(PART_NAMES[n] for n in parts),
                             bands=("; " + ", ".join(names)) if names else "",
                             band_text=("; " + ", ".join(texts)) if texts else "",
                             **VIEW_TEXT.get(view or photo_view(pieces), VIEW_TEXT["front"]))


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


ARM_OVER_SIDE = 0.7  # a sleeve touching the body below this share of collar -> body bottom hangs over its side


def photo_anchors(lab) -> dict:
    """The layout facts' anchors measured on the photo's panel map (labels.png, 0 none, 1+ NAMES): the collar's
    lowest point, each sleeve's shoulder top and armpit (the highest / lowest px of its border with the body),
    the body's lowest px. The notes used to give them by eye and were 25-35 px off (dfe2's armpits)."""
    import numpy as np
    from fullprint.layers import NAMES
    lab = np.asarray(lab)
    code = {k: NAMES.index(k) + 1 for k in NAMES}
    body = np.isin(lab, [code["F"], code["B"]])
    near = body.copy()
    for ax in (0, 1):
        for sh in (1, -1):
            near |= np.roll(body, sh, ax)
    out = {}
    for k in ("collar", "hood"):
        ys, xs = np.nonzero(lab == code[k])
        if len(ys):
            i = int(ys.argmax())
            out["collar_low" if k == "collar" else "hood_low"] = [int(xs[i]), int(ys[i])]
    for k in ("L", "R"):
        b = (lab == code[k]) & near
        ys, xs = np.nonzero(b)
        if len(ys) >= 5:
            out["shoulder" + k] = [int(xs[ys.argmin()]), int(ys.min())]
            out["armpit" + k] = [int(xs[ys.argmax()]), int(ys.max())]
    ys, xs = np.nonzero(body)
    if len(ys):
        out["body_bottom_y"] = int(ys.max())
    # An arm hanging along the body touches it down to the hem: its lowest point against the body is not the
    # armpit, which is hidden under the arm (gen0011: "armpits" at the hem made the notes useless).
    top = out.get("collar_low", out.get("hood_low"))
    for k in ("L", "R"):
        if "armpit" + k in out and top and "body_bottom_y" in out:
            span = out["body_bottom_y"] - top[1]
            if span > 0 and (out["armpit" + k][1] - top[1]) > ARM_OVER_SIDE * span:
                out["arm_over_side" + k] = out.pop("armpit" + k)
    words = []
    if "collar_low" in out:
        words.append("the collar's lowest point is at about x %d, y %d" % tuple(out["collar_low"]))
    side = {"R": "the person's right sleeve", "L": "the person's left sleeve"}
    for k in ("R", "L"):
        if "armpit" + k in out:
            words.append("%s's shoulder top is at about x %d, y %d and its lowest point against the body (the "
                         "armpit, or lower where the sleeve hangs over the body's side) at about x %d, y %d"
                         % ((side[k],) + tuple(out["shoulder" + k]) + tuple(out["armpit" + k])))
        elif "arm_over_side" + k in out:
            words.append("%s's shoulder top is at about x %d, y %d; that arm hangs over the body's side down to "
                         "about y %d, so its armpit is hidden under the arm: place it by the layout facts' row "
                         "count, not at the arm's lowest point"
                         % ((side[k],) + tuple(out["shoulder" + k]) + (out["arm_over_side" + k][1],)))
    out["sentence"] = ("Anchors on this photo, measured: " + "; ".join(words) + ".") if words else ""
    return out
