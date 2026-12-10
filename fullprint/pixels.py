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


BUILT = "labels_built.png"  # the map as the last harnessed build left it (from_labels with the harness on)
HAND_GROW = 2  # px around a hand change the harness keeps too (its smoothing would eat a fresh edit's ends)


def hand_zone(d: Path, lab: np.ndarray) -> np.ndarray | None:
    """Where the map was changed by hand since the last harnessed build (labels_drag, seam_graph_edit, labels_edit,
    the editor): the px that differ from labels_built.png, grown by HAND_GROW. labels_apply keeps them as they are:
    snap_all (the image model's stitch lines, 5-9 px off the groove on some bands) and even_bands (one width for a
    band that narrows in perspective) used to move a border the agent had just put on the stitches back where it was
    (the person: gen0011 cuff, gen0021 hem, gen0023 cuff, 2026-12-07). None when there is no build to compare with."""
    f = d / BUILT
    if not f.is_file():
        return None
    built = np.asarray(Image.open(f).convert("L"), np.int32)
    if built.shape != lab.shape:
        return None
    diff = built != lab
    if not diff.any():
        return None
    return cv2.dilate(diff.astype(np.uint8), np.ones((2 * HAND_GROW + 1,) * 2, np.uint8)) > 0


PERSON_LAB, PERSON_MASK = "labels_person.png", "person_mask.png"  # the map as the person last saved it from the
# editor, and every px they changed there
PERSON_GROW = 3  # px round the person's own change where border placement checks do not count
# the checks of WHERE a border lies: the person's own border is right (2026-12-10, gen0043: "tôi sửa đẹp rồi tại sao
# chấm điểm thấp" - the image model's stitch line ran 8 px beside their armhole on cloth with no groove, L 34)
PERSON_KINDS = ("off_seam", "seam_inside", "seam_far", "off_edge", "ragged", "jagged", "nick", "wavy", "uneven")


def mark_person(d: Path, before: np.ndarray | None, after: np.ndarray) -> None:
    """The person saved `after` from the editor over `before`: their changed px join person_mask.png and the map
    is kept as labels_person.png (a later change of those px by anything else ends the exemption)."""
    if before is None or before.shape != after.shape:
        return
    changed = before != after
    f = d / PERSON_MASK
    if f.is_file():
        old = np.asarray(Image.open(f).convert("L")) > 0
        if old.shape == changed.shape:
            changed |= old
    if not changed.any():
        return
    Image.fromarray((changed * 255).astype(np.uint8)).save(f)
    Image.fromarray(after.astype(np.uint8)).save(d / PERSON_LAB)


def person_zone(d: Path, lab: np.ndarray) -> np.ndarray | None:
    """px round the person's own edits that still hold (the map there as they saved it), grown by PERSON_GROW."""
    fm, fl = d / PERSON_MASK, d / PERSON_LAB
    if not fm.is_file() or not fl.is_file():
        return None
    m = np.asarray(Image.open(fm).convert("L")) > 0
    pl = np.asarray(Image.open(fl).convert("L"), np.int32)
    if m.shape != lab.shape or pl.shape != lab.shape:
        return None
    hold = m & (pl == lab)
    if not hold.any():
        return None
    return cv2.dilate(hold.astype(np.uint8), np.ones((2 * PERSON_GROW + 1,) * 2, np.uint8)) > 0


def save_labels(d: Path, lab: np.ndarray, note: str) -> int:
    """Keep the current map in the history, then write the new one. Returns the history depth."""
    hist = d / "labels_history"
    hist.mkdir(exist_ok=True)
    cur = d / "labels.png"
    if cur.is_file():
        stamp = f"{time.time():.3f}"
        (hist / f"{stamp}.png").write_bytes(cur.read_bytes())
        (hist / f"{stamp}.json").write_text(json.dumps({"note": note[:200]}))
        built = d / BUILT  # undo puts the build mark back too: else hand_zone compares with a later build
        if built.is_file():
            (hist / f"{stamp}.built").write_bytes(built.read_bytes())
    files = sorted(hist.glob("*.png"))
    for f in files[:-HISTORY]:
        f.unlink(missing_ok=True)
        f.with_suffix(".json").unlink(missing_ok=True)
        f.with_suffix(".built").unlink(missing_ok=True)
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
    built = last.with_suffix(".built")
    if built.is_file():  # labels_built.png as it was then: undoing past a labels_apply must not leave the newer build
        (d / BUILT).write_bytes(built.read_bytes())  # mark, which turned the hand edits back into "built" px (gen0011)
        built.unlink()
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
         defects: dict | None = None, seams: tuple | None = None) -> tuple[Image.Image, dict]:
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
    seam_info = {}
    if seams is not None:  # (traced px, judged middle): the stitches the image model traced, off_seam's yardstick
        traced, mid = seams[:2]
        seated = seams[2] if len(seams) > 2 else None
        kinds = [(traced & ~mid, SEAM_TRACED, "traced_px_here"), (mid, SEAM_JUDGED, "judged_px_here")]
        if seated is not None:
            kinds.append((seated & ~mid, SEAM_SEATED, "seated_px_here"))
        for m, colour, key in kinds:
            ys, xs = np.nonzero(m[y0:y1, x0:x1])
            seam_info[key] = int(len(xs))
            if scale >= 3:  # a dot in the middle of each px block: the border lines stay visible
                r = max(1, int(scale // 5))
                for y, x in zip(ys, xs):
                    cv2.circle(img, (int((x + 0.5) * scale), int((y + 0.5) * scale)), r, colour, -1)
            else:
                sel = cv2.resize(m[y0:y1, x0:x1].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                img[sel] = colour
        seam_info = {"seam_lines": {**seam_info, "traced_colour": list(SEAM_TRACED), "judged_colour": list(SEAM_JUDGED),
                                    "seated_colour": list(SEAM_SEATED),
                                    "note": "judged = the middle line off_seam measures a piece/piece border against "
                                            "(> 3 px off it within 15 px is flagged); traced = the rest of what the "
                                            "image model drew (outline-near, inside a pocket, hem stitching); seated "
                                            "= the judged line moved onto the photo's own narrow groove where one is "
                                            "clear: a border on EITHER the judged or the seated line is not off_seam"}}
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
    return out, {**extra, **seam_info, "box": [x0, y0, x1, y1], "scale": round(scale, 3), "size": [W, H], "ruler_px": RULER,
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
                  "uneven": (120, 255, 200), "off_seam": (0, 160, 90), "patch_off": (0, 90, 255), "seam_inside": (255, 60, 120), "seam_far": (200, 0, 160),
                  "off_edge": (255, 140, 0), "skin_in": (0, 255, 0), "warm_in": (120, 200, 0)}


SEAM_TRACED = (110, 200, 255)  # aop_view seams: what the image model traced (seamlines.png)
SEAM_JUDGED = (0, 255, 70)  # ... and the part off_seam judges borders against
SEAM_SEATED = (255, 150, 0)  # ... and that line moved onto the photo's groove (seamlines.seat)


PATCH_TOL = 10  # px: a patch pocket's border further than this from every stitch traced inside it is too big
PATCH_FAR = 40  # ... and no further (a pocket with no traced stitch near a border is not judged there)
PATCH_ON = ("F", "B")  # the pieces a patch is sewn on: its border with an arm / cuff over it is an occlusion


PATCH_EDGE = 18  # Sobel LAB within PATCH_EDGE_R px of a pocket border px: it sits on the opening's folded edge
PATCH_EDGE_R = 3


def patch_off(lab: np.ndarray, lines: np.ndarray, photo: np.ndarray | None = None) -> np.ndarray:
    """Patch pocket border px (against the body) PATCH_TOL..PATCH_FAR px from the nearest stitch traced inside the
    pocket. seamlines.guide ignores stitches deeper than PATCH_INSET inside a pocket (its topstitching), so a pocket
    painted 20-40 px too big - rounded corners, the body's band above it, past the kangaroo openings - was judged by
    no check (gen0023, 69f8: split 96 with the pocket wrong all round). Its own edge stitches lie 0-8 px inside."""
    from fullprint.seamlines import PATCH_PIECES
    out = np.zeros(lab.shape, bool)
    lines = lines[:lab.shape[0], :lab.shape[1]] > 0
    body = np.isin(lab, [NAMES.index(k) + 1 for k in PATCH_ON if k in NAMES])
    near_body = cv2.dilate(body.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    for name in PATCH_PIECES:
        if name not in NAMES:
            continue
        pk = lab == NAMES.index(name) + 1
        inside = lines[:pk.shape[0], :pk.shape[1]] & pk
        if not inside.any():
            continue
        d = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 3)
        out |= pk & near_body & (d > PATCH_TOL) & (d <= PATCH_FAR)
    if photo is not None and out.any():
        # a kangaroo pocket's opening is a folded, bound edge with its cover stitch 15-25 px inside: the border on
        # that fold (a strong edge, Sobel 20-37) is right; a pocket painted too big ends on flat cloth (~9) - gen0026
        g = cv2.cvtColor(photo[:lab.shape[0], :lab.shape[1]], cv2.COLOR_RGB2LAB).astype(np.float32)
        mag = np.sqrt(sum(cv2.Sobel(g[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g[..., c], cv2.CV_32F, 0, 1) ** 2
                          for c in range(3)))
        k = 2 * PATCH_EDGE_R + 1
        out &= cv2.dilate(mag, np.ones((k, k), np.uint8)) < PATCH_EDGE
    return out


# the body only: bands and pockets carry topstitching inside them, and a sleeve shows its own underarm seam along a
# raised arm (gen0016 R) - no border belongs there
INNER_PIECES = ("F", "B")
INNER_NEAR = 64  # px: the stitch starts within this of the outline (a cap / side seam runs in from it); deeper ones are
# a pocket's or a hood's stitching across the belly (69f8, gen0010, gen0023)
INNER_DEEP = 16  # px (2026-12-10: 8 -> 16, past off_seam's 15 px reach: a traced line 8 px beside the F/L border was flagged
# by both, gen0043 L 34): a traced stitch px this far from every border of its piece lies INSIDE the piece
INNER_LEN = 40  # px: a stretch of such stitch shorter than this is noise
INNER_SPAN = 12  # px: ... and it must run INTO the piece: its distance to the outline varies by this much
INNER_SLOPE = 0.25  # ... and by this share of its extent (box diagonal). Topstitch along a hem / sleeve opening keeps
# one distance from the outline (0.04-0.2 on 9 templates); a cap seam 0.28, a back strip's side seam 0.42


def seam_inside(lab: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Stitches the image model traced (seamlines.png) running deep inside one body / sleeve piece, from near the
    outline inwards: a seam the map has no border for - the sleeve cap painted as the body above the shoulder fold
    (round 34: the cap seam ran 90 px inside F, split 98, the fit's left side 41 px off), the underside of a sleeve
    painted as F below the armpit (agent_feedback a7ac933132), the back's strip on a turned body left in F
    (e73ae07ab2). off_seam judges only stitches running along a border (SEAM_SHARE), so no check saw these."""
    out = np.zeros(lab.shape, bool)
    lines = lines[:lab.shape[0], :lab.shape[1]] > 0
    if not lines.any():
        return out
    edge = np.zeros(lab.shape, bool)
    edge[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    edge[:, 1:] |= lab[:, :-1] != lab[:, 1:]
    edge[:-1] |= lab[:-1] != lab[1:]
    edge[1:] |= lab[:-1] != lab[1:]
    db = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 3)
    # depth inside the garment; the frame counts as outline (a hem cut by the frame: its stitching runs along it)
    g = np.pad((lab > 0).astype(np.uint8), 1)
    do = cv2.distanceTransform(g, cv2.DIST_L2, 3)[1:-1, 1:-1]
    ids = [NAMES.index(k) + 1 for k in INNER_PIECES if k in NAMES]
    cand = lines & np.isin(lab, ids) & (db >= INNER_DEEP)
    if not cand.any():
        return out
    joined = cv2.dilate(cand.astype(np.uint8), np.ones((5, 5), np.uint8))  # traced lines come dotted
    n, cc = cv2.connectedComponents(joined, connectivity=8)
    for i in range(1, n):
        comp = (cc == i) & cand
        if comp.sum() < INNER_LEN:
            continue
        dv = do[comp]
        ys, xs = np.nonzero(comp)
        span = float(dv.max() - dv.min())
        extent = float(np.hypot(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
        if float(dv.min()) <= INNER_NEAR and span >= INNER_SPAN and span >= INNER_SLOPE * extent:
            out |= comp
    return out


OCCLUSION_EDGES = True  # off_edge also judges piece / piece borders with no traced stitch within OCCLUSION_FAR
OCCLUSION_FAR = 15
EDGE_RIDGE = 0.6  # a px at least this share of the strongest gradient within 3 px lies on that edge (its blend)
EDGE_FLOOR = 0.5  # share of the border's median gradient: weaker is flat cloth texture, no edge


def off_edge_px(mag: np.ndarray, border: np.ndarray) -> np.ndarray:
    """Border px 3-8 px from any edge of the photo: an edge is the strongest quarter of the border's gradients, or
    a local ridge (a px within EDGE_RIDGE of the strongest gradient within 3 px, above EDGE_FLOOR x the border's
    median gradient). Only the global quarter flagged a border on the 2-px blend of a dim edge (a sleeve in shade on
    a dark backdrop) when brighter edges elsewhere set the bar."""
    strong = mag > np.percentile(mag[border], 75)
    floor = EDGE_FLOOR * float(np.median(mag[border]))
    ridge = (mag >= EDGE_RIDGE * cv2.dilate(mag, np.ones((7, 7), np.uint8))) & (mag > floor)
    near = cv2.distanceTransform((~(strong | ridge)).astype(np.uint8), cv2.DIST_L2, 3)  # on some edge: fine
    beside = cv2.distanceTransform((~strong).astype(np.uint8), cv2.DIST_L2, 3)  # a strong edge it should be on
    return (near > 2) & (beside <= 8)


RAGGED_SEAM_MIN = 3  # px: a lone 1-2 px step on a piece / piece seam is a curve's rounding (gen0027 F/L), not a tooth
HAND_RIM = 2  # px from skin outside the garment (fingers over a sleeve) where outline shape / blend flags are skipped


def hand_rim(lab: np.ndarray, photo: np.ndarray, r: int = HAND_RIM) -> np.ndarray:
    """px within `r` of skin lying outside the garment (an occluding hand): the outline there is the hand's own
    contour (finger gaps, a 1-2 px skin / cloth blend), not the painted map's."""
    # pale lit fingertips / nails fall under skin()'s saturation bar but are warmer than the cloth beside them
    sk = (lab == 0) & (skin(photo) | warm_lit(lab, photo))
    if not sk.any():
        return np.zeros(lab.shape, bool)
    return cv2.dilate(sk.astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)) > 0


JUNCTION_R = 2  # px round a point where three regions meet (two pieces and none, or three pieces)


def junction_zone(lab: np.ndarray, r: int = JUNCTION_R) -> np.ndarray:
    """px within `r` of a point where three or more regions (none counts) meet: any smoothing rounds such a corner
    off, so the jagged check (a blur of each region) always flags 1-2 px there that no edit can take away - agents
    reported it on every band (gen0011, gen0019, gen0021, gen0023 cuff tips and L/cuff/F corners)."""
    p = np.pad(lab, 1, mode="edge")
    h, w = lab.shape
    win = [p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    a = win[4]
    other = [np.where(x != a, x, -1) for x in win]
    first = np.max(other, axis=0)  # one other label (or -1)
    second = np.zeros(lab.shape, bool)
    for x in other:
        second |= (x >= 0) & (x != first)
    if not second.any():
        return second
    return cv2.dilate(second.astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)) > 0


def defect_maps(photo: np.ndarray, lab: np.ndarray, garment: np.ndarray,
                white: np.ndarray | None = None, lines: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The px of each defect kind (see issues)."""
    h, w = lab.shape
    _, defects = quality.measure_template(photo, lab, garment)
    maps = {k_: defects[k_] for k_ in ("fringe", "uncovered", "bleed") if k_ in defects}
    if "uncovered" in maps and "fringe" in maps:
        maps["uncovered"] = linked_uncovered(maps["uncovered"], maps["fringe"], garment)
    # those compare each px with the mean colour round it (a dark door frame drags the wall's mean away): on the
    # white garment photo a bright saturated px next to neutral cloth is wall / skin, never cloth left out
    wall = wall_px(lab, photo) | wall_gap_zone(lab, photo) | warm_lit(lab, photo) | backdrop_like(lab, photo)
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
    jz = junction_zone(lab) | band_tip_zone(lab)
    maps["jagged"] = jag & ~jz
    # a corner where three regions meet, or a band's pointed tip, rounds under any smoothing: `ragged` kept the
    # same px there after every rebuild (gen0027 collar, agent_feedback 6501c031fd)
    maps["ragged"] = (_clusters(ragged_seams(lab), RAGGED_SEAM_MIN) | _clusters(ragged_outline(lab))) & ~jz
    maps["cloth_out"] = cloth_left_out(lab, photo)
    maps["wall_in"] = tinted_edge(lab, photo) | dark_wall_in(lab, photo)  # a light / saturated or a dark backdrop
    maps["island"] = islands(lab)
    maps["nick"] = nicks(lab)
    # a band's rim curving on past its tip (band_tip_rims) is a 2-3 px line by nature: not a nick / ragged edge
    rim = band_rim_zone(lab, photo)
    if rim.any():
        for k_ in ("nick", "ragged", "jagged"):
            maps[k_] = maps[k_] & ~rim
    # a hand / fingers in front of the garment: the outline follows the fingers, whose gaps are sharp by nature
    # and whose rim blends skin into cloth over 1-2 px - neither is a fault of the map (gen0027 L, the person's own
    # split: 66 px flagged along the fingers, 77). Cloth left out wider than the blend still shows beyond HAND_RIM.
    hand = hand_rim(lab, photo)
    if hand.any():
        for k_ in ("nick", "ragged", "jagged", "fringe", "off_edge"):
            if k_ in maps:
                maps[k_] = maps[k_] & ~hand
    maps["wavy"] = wavy_seams(lab)
    maps["uneven"] = uneven_bands(lab)
    if lines is not None:  # the stitches the image model traced (seamlines.png)
        from fullprint.seamlines import far_lines, off_lines
        maps["off_seam"] = off_lines(lab, lines, photo=photo)
        maps["seam_far"] = far_lines(lab, lines)  # 15-40 px beside its stitches: beyond off_seam's reach
        maps["patch_off"] = patch_off(lab, lines, photo)
        maps["seam_inside"] = seam_inside(lab, lines)
    g = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    mag = np.sqrt(sum(cv2.Sobel(g[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g[..., c], cv2.CV_32F, 0, 1) ** 2
                      for c in range(3)))
    right, down = borders(lab)
    border = right | down
    if lines is not None and lines.any():
        # piece / piece seams are judged against the traced stitches (off_seam): a seam centred in its stitch groove
        # sits 2-3 px from the groove's flanks, which this edge rule would flag. Only the outline is judged here.
        g = lab > 0
        outer = np.zeros_like(border)
        outer[:, :-1] |= right[:, :-1] & (g[:, :-1] != g[:, 1:])
        outer[:-1, :] |= down[:-1, :] & (g[:-1, :] != g[1:, :])
        if OCCLUSION_EDGES:
            # a piece / piece border with no traced stitch near it is no seam but one piece lying over the other (an
            # arm hanging over the body's side, a pocket's opening): it must sit on the photo's edge as the outline
            # does. Judged by no check, the painted map's round blobs of a sleeve into the body passed (gen0023)
            traced = cv2.dilate((lines > 0).astype(np.uint8), np.ones((2 * OCCLUSION_FAR + 1,) * 2, np.uint8)) > 0
            outer |= border & ~traced
        border = outer
    if border.any():
        # a white shirt on a white wall: the 1-px grey rim of the cloth is the only edge and the noise round it
        # moves the "strongest" one px to px - no border position passes (gen0019 collar, 2026-12-08)
        maps["off_edge"] = border & off_edge_px(mag, border) & ~same_tone(lab, photo)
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
    # pale lit fingertips / nails, warm backdrop or hair painted as the piece: warmer than the neutral white cloth
    # beside them though under skin()'s saturation bar (gen0024: 4.4k px of fingertips, skin_in saw 182)
    maps["warm_in"] = warm_in(lab, photo) & ~maps["skin_in"]
    # a thin occluder cut out of a piece (a necklace): its edges are not outline faults, the geometry bridges it
    gap = bridge_labels(lab) != lab
    if gap.any():
        zone = cv2.dilate(gap.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        for k_ in maps:
            maps[k_] = maps[k_] & ~zone
    return maps


def issues(photo: np.ndarray, lab: np.ndarray, garment: np.ndarray, k: int = 12, half: int = 48,
           white: np.ndarray | None = None, lines: np.ndarray | None = None, maps: dict | None = None) -> list[dict]:
    """Where the map looks wrong, worst first: [{box, kinds: {kind: px}, score}]. Kinds:
    fringe / uncovered / bleed (fullprint/steps/edges: cloth left out, wall or skin coloured over), jagged (any border
    off its own smoothed line: staircases and spurs, panel borders included), ragged (a piece/piece seam off its smoothed line at seam scale,
    steps of 3-10 px, or clustered teeth / notches on the outline: smooth_borders fixes it), off_edge (a border with no edge in the
    photo under it but a strong one within 2-8 px: misplaced), skin_in (skin px labelled garment)."""
    h, w = lab.shape
    if maps is None:
        maps = defect_maps(photo, lab, garment, white, lines)
    weight = {"fringe": 2, "uncovered": 2, "bleed": 2, "jagged": 1, "ragged": 1.5, "cloth_out": 2, "wall_in": 2, "island": 2, "nick": 2, "wavy": 1.5, "uneven": 1.5, "off_seam": 1.5, "patch_off": 1.5, "seam_inside": 2, "seam_far": 2, "off_edge": 1.5, "skin_in": 2, "warm_in": 2}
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
                # twicing (2 S - S S): a plain Gaussian pulls a curve inwards by ~sigma^2 / 2R (2 px on da6b54's
                # 3 px collar), so wavy_seams flagged smooth curves and flatten_seams pared them; twicing keeps
                # the curve's own bend and still takes waves of ~10-40 px out
                s1 = cv2.GaussianBlur(pts[None], (0, 0), sigmaX=flatten, sigmaY=0)
                smf = (2 * s1 - cv2.GaussianBlur(s1, (0, 0), sigmaX=flatten, sigmaY=0))[0]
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
# what each band is sewn to: a band lying over another piece (a cuff on the body, the forearm across it) only
# touches it - that edge is no seam (b9b8's cuff on F was grown into F as two lobes and a tongue into R)
BAND_SEWN = {"collar": ("F", "B", "hood"), "cuff": ("L", "R"), "hem": ("F", "B", "pocket")}


BAND_THIN = 4.0  # a band's seam at least this many times its width long: a strip whose width can be evened


def _thin_band(sewn: np.ndarray, med: float) -> bool:
    """Whether the band is a thin strip along its seam. A cuff seen end-on (a wrist towards the camera) is about as
    tall as wide: its width from the "free" edge mixes in its sides, and evening it domed b9b8's cuff seam ~15 px."""
    return float(sewn.sum()) >= BAND_THIN * max(med, 1.0)


def _end_zone(med: float) -> float:
    """px round a band's end (where it meets the outline) its width is not judged nor evened: the nearest free px
    there is the band's side. 25 px fixed left a 60 px hem domed ~10 px near its ends (b9b8)."""
    return max(25.0, 1.5 * med)


def _sewn_to(lab: np.ndarray, name: str) -> np.ndarray:
    """Px of the pieces the band `name` is sewn to."""
    vals = []
    for k in BAND_SEWN.get(name, ()):
        try:
            vals.append(label_value(k))
        except PixelError:
            pass
    return np.isin(lab, vals)


def _frame_cut(m: np.ndarray, dmap: np.ndarray) -> np.ndarray | None:
    """Px of the band `m` nearer the photo's frame than its free edge (a hem cut off by the frame): its width there
    is unknown - its free edge lies outside the photo - so it is neither judged nor evened. Measured from the free
    edges left (the hem's ends), it read as far too wide and even_bands cut a diagonal strip of B through it into
    three parts (gen0018, a back view: hem fit coverage 0.40). None when the band does not touch the frame."""
    fr = np.zeros(m.shape, bool)
    fr[0], fr[-1] = m[0], m[-1]
    fr[:, 0] |= m[:, 0]
    fr[:, -1] |= m[:, -1]
    if fr.sum() < 4:
        return None
    return cv2.distanceTransform((~fr).astype(np.uint8), cv2.DIST_L2, 3) < dmap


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
        for m in _band_comps(lab == v):
            out |= _uneven_one(lab, m, name, k3)
    return _clusters(out, 8)


def _band_comps(m: np.ndarray, min_px: int = 200) -> list[np.ndarray]:
    """Each band of one label on its own: both cuffs share the label `cuff` (a raised wrist's cuff and one seen
    slanting into a pocket), and one width / one length for both judged neither (gen0026: 41 px flagged)."""
    n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return [cc == i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_px]


def _uneven_one(lab: np.ndarray, m: np.ndarray, name: str, k3: np.ndarray) -> np.ndarray:
    out = np.zeros(lab.shape, bool)
    g = lab > 0
    # the band's free edge (onto not garment) and its sewn edge (onto another piece)
    free = m & (cv2.dilate((~g).astype(np.uint8), k3) > 0)
    sewn = m & (cv2.dilate(_sewn_to(lab, name).astype(np.uint8), k3) > 0) & ~free
    if free.sum() < 20 or sewn.sum() < 20:
        return out
    # where the band ends at the garment's outline (a collar at the shoulder) it tapers: not counted
    triple = free & (cv2.dilate((g & ~m).astype(np.uint8), k3) > 0)
    if triple.any():
        sewn &= cv2.distanceTransform((~triple).astype(np.uint8), cv2.DIST_L2, 3) > 25
    if sewn.sum() < 20:
        return out
    dmap = cv2.distanceTransform((~free).astype(np.uint8), cv2.DIST_L2, 3)
    cut = _frame_cut(m, dmap)
    if cut is not None:
        sewn &= ~cut
        if sewn.sum() < 20:
            return out
    # the width against its own mean along ~60 px of the seam (it may change slowly with the view): a jump is
    # a kink
    wsum = cv2.boxFilter(np.where(sewn, dmap, 0).astype(np.float32), -1, (61, 61), normalize=False)
    wcnt = cv2.boxFilter(sewn.astype(np.float32), -1, (61, 61), normalize=False)
    local = wsum / np.maximum(wcnt, 1)
    med = float(np.median(dmap[sewn]))
    if not _thin_band(sewn, med):
        return out
    if triple.any():
        sewn &= cv2.distanceTransform((~triple).astype(np.uint8), cv2.DIST_L2, 3) > _end_zone(med)
    return sewn & ((np.abs(dmap - local) > np.maximum(2.5, 0.12 * local)) |
                   (np.abs(dmap - med) > max(3.0, 0.15 * med)))


def _band_parts(lab: np.ndarray, v: int, name: str | None = None, comp: np.ndarray | None = None):
    """(band mask, its free edge, its sewn edge away from the ends, the band's median width) or None. `comp`: one
    band of the label (_band_comps) instead of all of them."""
    k3 = np.ones((3, 3), np.uint8)
    m = (lab == v) if comp is None else comp
    if m.sum() < 200:
        return None
    g = lab > 0
    free = m & (cv2.dilate((~g).astype(np.uint8), k3) > 0)
    to = _sewn_to(lab, name) if name else (g & ~m)
    sewn = m & (cv2.dilate(to.astype(np.uint8), k3) > 0) & ~free
    triple = free & (cv2.dilate((g & ~m).astype(np.uint8), k3) > 0)
    dt = cv2.distanceTransform((~triple).astype(np.uint8), cv2.DIST_L2, 3) if triple.any() else None
    if dt is not None:
        sewn &= dt > 25
    if free.sum() < 20 or sewn.sum() < 20:
        return None
    dmap = cv2.distanceTransform((~free).astype(np.uint8), cv2.DIST_L2, 3)
    cut = _frame_cut(m, dmap)
    if cut is not None:
        sewn &= ~cut
        if sewn.sum() < 20:
            return None
    med = float(np.median(dmap[sewn]))
    if not _thin_band(sewn, med):
        return None
    if dt is not None:  # near an end the nearest free px is the band's side, not its opening: off by ~ its width
        sewn &= dt > _end_zone(med)
        if sewn.sum() < 20:
            return None
    return m, free, triple, dmap, med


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
        for comp in _band_comps(lab == v):
            if (bad & comp).any():
                out = _even_one(out, v, name, comp)
    return out


def _even_one(out: np.ndarray, v: int, name: str, comp: np.ndarray) -> np.ndarray:
    """even_bands for one band (comp: its px on the map before any band was evened)."""
    out = out.copy()
    if True:
        parts = _band_parts(out, v, name, comp=comp & (out == v))
        if parts is None:
            return out
        m, free, triple, dmap, med = parts
        g = m | _sewn_to(out, name)  # the band moves only over what it is sewn to
        # the band's reach: px close to its free edge, not near its ends, on the band or on a piece next to it
        reach = g & (dmap <= med + 12)
        cut = _frame_cut(m, dmap)
        if cut is not None:  # the frame cuts the band there: its width is unknown
            reach &= ~cut
        if triple.any():
            reach &= cv2.distanceTransform((~triple).astype(np.uint8), cv2.DIST_L2, 3) > _end_zone(med)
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
        ys, xs = np.nonzero((out == v) & near_band)
        if len(xs):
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


BAND_KEEP = 0.75  # a harness step may leave a rib band no less than this share of its px


def keep_bands(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """`after` with every rib band (collar, cuff, hem) a step shrank below BAND_KEEP of its px given back: on a small
    photo a band is 2-5 px wide and snap_outline / flatten_seams pared da6b54's collar from 411 to 195 px, so the
    template build dropped it and the collar had no print at all."""
    from fullprint.layers import NAMES
    out = after
    for name in BAND_SEWN:
        if name not in NAMES:
            continue
        v = NAMES.index(name) + 1
        was = before == v
        n = int(was.sum())
        if n and int((after == v).sum()) < BAND_KEEP * n:
            out = out.copy() if out is after else out
            out[was] = v
    return out


def harness(lab: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """Every basic border defect the checks know, fixed in order: stray patches, cloth left out / skin taken in
    and the outline on the colour change (snap_outline), uneven bands (a kinked collar seam), wavy seams, then
    ragged seams and outline. Each step only acts where its check flags something, so a clean map stays."""
    out = peel_dark_wall(lab, photo)  # a dark backdrop taken in first: the outline is then on cloth
    # fingertips / nails / warm hair painted as the piece: out, before the outline snaps onto the colour change
    # (the agent cut 8 fingertips with polygons, 60 turns, rounds 24-25)
    warm = warm_in(out, photo)
    if warm.any():
        out = out.copy()
        out[warm] = 0
    out = keep_bands(out, snap_outline(out, photo))
    out = even_bands(out)
    wv = wavy_seams(out)
    if wv.any():
        before = out
        n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(wv.astype(np.uint8), np.ones((31, 31), np.uint8)))
        for i in range(1, n):
            x, y, w_, h_, _a = st[i]
            out = flatten_seams(out, box=[x - 20, y - 20, x + w_ + 20, y + h_ + 20])
        out = keep_bands(before, out)
    out = smooth_borders(out, only_ragged=True)
    out = fill_nicks(out)
    # smoothing may round a corner of cloth back off (the armpit under a sleeve's hem): add it back, no smoothing
    for _ in range(2):
        lo = cloth_left_out(out, photo)
        if not lo.any():
            break
        out = _join_nearest(out, lo)
    out = fill_nicks(peel_dark_wall(peel_wall_gaps(out, photo), photo))  # smoothing may close a wall gap's mouth again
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
    # the scene's wall seen through a gap narrower than the arm beside it is pale too (gen0032)
    return (out & ~scene_backdrop(lab, photo)) | band_tip_rims(lab, photo) | cloth_between(lab, photo)


BETWEEN_SAT, BETWEEN_VAL = 45, 70  # cloth_between: neutral (HSV S <) and not dark (V >) px
BETWEEN_REACH = 30  # ... within this many px of the garment
BETWEEN_SKIN = 0.5  # ... in a patch whose ring off the garment (not dark) is at least this share skin
BETWEEN_WARM = 20  # ... and not warm (R - B >=): hair
BETWEEN_MIN = 20  # ... of at least this many px
BETWEEN_BACKDROP = 12  # ... and not within this LAB distance of the scene's backdrop (frame_backdrop)


def _has_cap(lab: np.ndarray) -> bool:
    for name in ("crown", "brim", "brimunder"):
        try:
            if (lab == label_value(name)).any():
                return True
        except PixelError:
            pass
    return False


def cloth_between(lab: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """Neutral, not dark px off the garment in a patch that touches it and is otherwise held in by skin: the cloth
    in shadow between the fingers of a hand on the hip (gen0037, the person 2026-12-10). cloth_left_out looks only
    6 px out and wants a tinted outside; here the patch reaches ~20 px in, the backdrop beyond the hand is a neutral
    charcoal and its grey (V 125-165) is far from pale. A patch of the scene's backdrop colour (a white wall seen
    between the fingers) or running on past BETWEEN_REACH (a grey wall behind a shoulder) is the scene."""
    out = np.zeros(lab.shape, bool)
    g = (lab > 0).astype(np.uint8)
    if not g.any() or _has_cap(lab):  # written for a white garment worn on a body, not a cap on a head
        return out
    hsv = cv2.cvtColor(photo, cv2.COLOR_RGB2HSV)
    sk = skin(photo)
    dout = cv2.distanceTransform(1 - g, cv2.DIST_L2, 3)
    # looked for twice as far as kept: a patch that runs on past BETWEEN_REACH is the scene (a grey wall behind a
    # shoulder, gen0011), not cloth held in between fingers
    # neutral as the white cloth's shadow is (R - B ~0-5): brown hair passes the saturation bar but is warm (gen0039)
    warm = photo[..., 0].astype(np.int16) - photo[..., 2].astype(np.int16) >= BETWEEN_WARM
    cand = (g == 0) & (hsv[..., 1] < BETWEEN_SAT) & (hsv[..., 2] > BETWEEN_VAL) & (dout <= 2 * BETWEEN_REACH) & ~sk \
        & ~warm
    if not cand.any():
        return out
    n, cc, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    touch = cv2.dilate(g, np.ones((3, 3), np.uint8)).astype(bool)
    h, w = lab.shape
    L = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    L[..., 0] *= 100 / 255
    L[..., 1:] -= 128
    bk = frame_backdrop(lab, photo)
    k5 = np.ones((5, 5), np.uint8)
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if area < BETWEEN_MIN or x == 0 or y == 0 or x + ww >= w or y + hh >= h:
            continue
        x0, y0, x1, y1 = max(0, x - 12), max(0, y - 12), min(w, x + ww + 12), min(h, y + hh + 12)
        m = cc[y0:y1, x0:x1] == i
        if (touch[y0:y1, x0:x1] & m).sum() < 8 or dout[y0:y1, x0:x1][m].max() > BETWEEN_REACH:
            continue
        # held in by skin: of its ring off the garment (the dark shadow deep between the fingers not counted) at
        # least BETWEEN_SKIN skin - a blurred street seen between an arm and the neck is mostly street (gen0036)
        ring = cv2.dilate(m.astype(np.uint8), k5).astype(bool) & ~m & (g[y0:y1, x0:x1] == 0) \
            & (hsv[y0:y1, x0:x1, 2] > BETWEEN_VAL)
        if not ring.any() or sk[y0:y1, x0:x1][ring].mean() < BETWEEN_SKIN:
            continue
        if bk is not None and np.linalg.norm(L[y0:y1, x0:x1][m].mean(0) - bk) < BETWEEN_BACKDROP:
            # the scene's wall seen between the fingers. Not "nearer the wall than the cloth": the cloth's shadow
            # there (L ~50) sits midway between a charcoal wall (20) and the lit cloth (83)
            continue
        out[y0:y1, x0:x1] |= m
    return out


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


TIP_SHARE = 0.55  # a band px whose 13 px box holds under this share of the band's median share: its pointed end
TIP_ZONE_R = 3


def band_tip_zone(lab: np.ndarray) -> np.ndarray:
    """Px within TIP_ZONE_R of a band's pointed end (a collar / cuff tip): the garment's outline turns sharply
    there, so any smoothing rounds it and `ragged` / `jagged` flag px no edit can take away (gen0027 collar tip on
    the outline, 6 px after every rebuild). Judged against the band's own share so a thin band stays measured."""
    out = np.zeros(lab.shape, bool)
    for name in BAND_PIECES:
        try:
            v = label_value(name)
        except PixelError:
            continue
        A = (lab == v)
        if A.sum() < 50:
            continue
        share = cv2.boxFilter(A.astype(np.float32), -1, (13, 13))
        med = float(np.median(share[A]))
        tip = A & (share < TIP_SHARE * med)
        if tip.any():
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TIP_ZONE_R + 1,) * 2)
            out |= cv2.dilate(tip.astype(np.uint8), k).astype(bool)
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


WARM_TINT = 15  # R-B above the cloth nearby: a sunlit skin highlight, pale but warm (cloth R-B ~0, it +25..40)


WARM_IN_TINT = 25  # R-B above the piece's own cloth within 15 px: a fingertip / nail painted as garment
WARM_IN_ABS = 35  # and R-B itself: fingertips / nails 45-70; warm light bounced onto the cloth's edge 15-25
WARM_IN_VAL = 185  # and lit (R >=): a fingertip on the shirt is bright (R 215-240); the cloth in the shadow under a
# forearm lying across the body takes the skin's warm bounce (R 145-175, R-B ~43) and was cut out (gen0043, 2026-12-10)
WARM_IN_MIN = 30  # px of one such spot (a lone warm px is a print speck / shadow)
WARM_IN_DEEP = 9  # px from outside the garment: a spot must reach this deep ...
# ... with this many px. A fingertip lies 20-30 px into the piece; the outline's 1-2 px blend and the warm light a
# tan backdrop bounces onto the cloth's edge (5-8 px, dfe2c0de0006) do not
WARM_IN_CORE = 10


def warm_in(lab: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """Garment px warmer (R >= G >= B, R-B more than WARM_IN_TINT above the same piece's px within 15 px) than the
    cloth round them, in spots of >= WARM_IN_MIN px touching px outside the garment: fingers / nails resting on the
    shirt painted as the piece. On the white garment image the cloth is neutral (R-B ~0-5) and lit fingertips are
    pale (S ~50, under skin()'s saturation bar) but warm (R-B 40-70): skin_in caught 182 of ~4.4k such px (gen0024)."""
    r, gr, b = (photo[..., i].astype(np.float32) for i in range(3))
    tint = r - b
    out = np.zeros(lab.shape, bool)
    on = lab > 0
    outside = cv2.dilate((~on).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    for p in np.unique(lab[on]):
        g = (lab == p).astype(np.float32)
        n = cv2.boxFilter(g, -1, (31, 31), normalize=False)
        # the median-like base: the piece's tint with the warm px themselves down-weighted (a 30 px fingertip in a
        # 31 px box would lift a plain mean); a clipped tint keeps the base on the cloth
        base = cv2.boxFilter(np.minimum(tint, 15) * g, -1, (31, 31), normalize=False) / np.maximum(n, 1)
        out |= (lab == p) & (r >= gr) & (gr >= b) & (tint - base > WARM_IN_TINT) & (tint >= WARM_IN_ABS) \
            & (r >= WARM_IN_VAL)
    if not out.any():
        return out
    n_, cc, stats, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), connectivity=8)
    keep = np.zeros(n_, bool)
    touch = np.bincount(cc[outside & out], minlength=n_)
    # thick, not the 1-2 px blend of the outline with the skin / a warm backdrop beside it (every sample had one)
    deep = cv2.distanceTransform(on.astype(np.uint8), cv2.DIST_L2, 3) >= WARM_IN_DEEP
    core = np.bincount(cc[deep & out], minlength=n_)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= WARM_IN_MIN) & (touch[1:] > 0) & (core[1:] >= WARM_IN_CORE)
    return keep[cc]


def warm_lit(lab: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """Px outside the garment warmer (R >= G >= B, R-B more than WARM_TINT above the garment px within 15 px) than
    the cloth beside them: skin in bright sun is nearly white (S ~30) yet warm, never cloth left out. Cloth in a warm
    shadow is as warm as the cloth beside it, so it is not taken."""
    r, gr, b = (photo[..., i].astype(np.float32) for i in range(3))
    tint = r - b
    g = (lab > 0).astype(np.float32)
    n = cv2.boxFilter(g, -1, (31, 31), normalize=False)
    mean = cv2.boxFilter(tint * g, -1, (31, 31), normalize=False) / np.maximum(n, 1)
    return (lab == 0) & (n > 3) & (r >= gr) & (gr >= b) & (tint - mean > WARM_TINT)


BACKDROP_NEAR = 2.0  # dE: a px outside the garment this much closer to the backdrop beside it than to the cloth
BACKDROP_SAME = 6.0  # dE: cloth and backdrop closer than this: the edge can not be judged by colour at all


SMOOTH_RATIO = 0.5  # a px outside whose local detail is under this share of the cloth's beside it: backdrop
SMOOTH_CLOTH = 1.0  # the cloth's detail (mean |grey - blur 1.5|) must be at least this to judge by it
# and at most this: a ring full of hair / fold edges (9129c0de0001 F, 6.9) makes any cloth look smooth beside it - a
# blurred white shirt left out under the hair went unflagged
SMOOTH_CLOTH_MAX = 4.0


def _side_means(lab: np.ndarray, photo: np.ndarray):
    """(LAB photo, cloth mean 3-10 px in, its count, backdrop mean 6-16 px out, its count, cloth detail mean,
    px detail = median 5x5 of |grey - blur 1.5|): what backdrop_like / same_tone compare."""
    g = (lab > 0).astype(np.uint8)
    din = cv2.distanceTransform(g, cv2.DIST_L2, 3)
    dout = cv2.distanceTransform(1 - g, cv2.DIST_L2, 3)
    L = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    L[..., 0] *= 100 / 255
    L[..., 1:] -= 128

    def mean(ring, img):
        r = ring.astype(np.float32)
        n = cv2.boxFilter(r, -1, (31, 31), normalize=False)
        if img.ndim == 2:
            return cv2.boxFilter(img * r, -1, (31, 31), normalize=False) / np.maximum(n, 1), n
        return np.dstack([cv2.boxFilter(img[..., c] * r, -1, (31, 31), normalize=False) for c in range(3)]) / \
            np.maximum(n, 1)[..., None], n

    cring = (din >= 3) & (din <= 10)
    cloth, nc = mean(cring, L)
    back, nb = mean((g == 0) & (dout >= 6) & (dout <= 16), L)
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.5))
    tex_c, _ = mean(cring, hp)
    tex = cv2.medianBlur(np.clip(hp * 8, 0, 255).astype(np.uint8), 5).astype(np.float32) / 8
    return L, cloth, nc, back, nb, tex_c, tex, dout


def same_tone(lab: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """Where the cloth beside the outline and the backdrop beside it are within BACKDROP_SAME (a white shirt on a
    white wall): colour can not place the outline there."""
    _, cloth, nc, back, nb, *_ = _side_means(lab, photo)
    return (nc > 5) & (nb > 5) & (np.linalg.norm(cloth - back, axis=2) < BACKDROP_SAME)


def backdrop_like(lab: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """Px outside the garment (within 12 px of it) whose colour is the backdrop's rather than the cloth's: closer
    (LAB) to the mean of the not-garment px 6-16 px out than to the mean of the cloth 3-10 px in, or anywhere the two
    means are within BACKDROP_SAME (a white shirt on a white wall: colour can not tell them apart, so a colour check
    must not flag it). `fringe` / `uncovered` compare a px with its own neighbourhood and took grey wall, background
    bokeh and white wall for cloth left out (agents' second most voted check complaint, 2026-12-07: 9129c0de0007,
    gen0013 R, gen0017 hem, gen0018 R, 69f8da hood, gen0019 neck). Cloth left out is the cloth's colour: it stays.
    Also backdrop: a px far smoother than the cloth beside it (detail < SMOOTH_RATIO of the cloth's) - out-of-focus
    bokeh as light as a white sleeve (gen0013 R, 2026-12-08) and flat wall in a corner whose backdrop mean the jeans
    beside drag dark (gen0017 hem): the whitened cloth keeps its weave and creases, a blurred backdrop has none."""
    L, cloth, nc, back, nb, tex_c, tex, dout = _side_means(lab, photo)
    near = (lab == 0) & (dout <= 12)
    if not near.any():
        return near
    d_c = np.linalg.norm(L - cloth, axis=2)
    d_b = np.linalg.norm(L - back, axis=2)
    same = np.linalg.norm(cloth - back, axis=2) < BACKDROP_SAME
    smooth = (tex_c >= SMOOTH_CLOTH) & (tex_c <= SMOOTH_CLOTH_MAX) & (tex < SMOOTH_RATIO * tex_c)
    return near & (nc > 5) & (((nb > 5) & ((d_b + BACKDROP_NEAR < d_c) | same)) | smooth) | scene_backdrop(lab, photo)


FRAME_BAND = 6  # px along the photo's top / sides sampled for the scene's backdrop colour
FRAME_TOP = 0.6  # share of the height of the sides sampled (lower down: legs, floor, trousers)
FRAME_SPREAD = 4.0  # dE: the frame samples' median distance to their median above this: no single backdrop
FRAME_NEAR = 4.0  # dE: a px this close to the scene's backdrop colour is backdrop


def frame_backdrop(lab: np.ndarray, photo: np.ndarray):
    """The scene's backdrop colour (LAB, as _side_means) from the not-garment px along the photo's top and the upper
    sides, or None when they are not one colour (a busy scene)."""
    h, w = lab.shape
    m = np.zeros((h, w), bool)
    top = int(h * FRAME_TOP)
    m[:FRAME_BAND] = True
    m[:top, :FRAME_BAND] = True
    m[:top, w - FRAME_BAND:] = True
    m &= lab == 0
    if m.sum() < 200:
        return None
    L = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    L[..., 0] *= 100 / 255
    L[..., 1:] -= 128
    px = L[m]
    med = np.median(px, axis=0)
    if np.median(np.linalg.norm(px - med, axis=1)) > FRAME_SPREAD:
        return None
    return med


def scene_backdrop(lab: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """Px off the garment (within 12 px) of the scene's backdrop colour (frame_backdrop, within FRAME_NEAR) where the
    cloth beside is clearly not that colour: the wall seen through a narrow gap between a hanging arm and the body.
    backdrop_like compares with the not-garment px 6-16 px out, but in a gap narrower than that they are the arm's
    skin, so the white wall there read as white cloth left out - `uncovered`, `fringe` and `cloth_out` flagged a
    border sitting on a 220-Sobel edge (gen0032 F/R, agent_feedback 3c160a95e5). A lit cloth strip left out stays:
    the cloth beside it is lit too, so it is not closer to the wall than to the cloth."""
    out = np.zeros(lab.shape, bool)
    bk = frame_backdrop(lab, photo)
    if bk is None:
        return out
    L, cloth, nc, *_, dout = _side_means(lab, photo)
    near = (lab == 0) & (dout <= 12) & (nc > 5)
    if not near.any():
        return out
    d_f = np.linalg.norm(L - bk, axis=2)
    d_c = np.linalg.norm(L - cloth, axis=2)
    apart = np.linalg.norm(cloth - bk, axis=2) >= BACKDROP_SAME
    return near & apart & (d_f < FRAME_NEAR) & (d_f + BACKDROP_NEAR < d_c)


LINK_PX = 3.5  # the strip off the garment's edge a cloth patch left out must reach the garment through
LINK_SHARE = 0.2  # share of that strip (beside the patch) that must look like cloth (fringe)


def linked_uncovered(unc: np.ndarray, fringe: np.ndarray, garment: np.ndarray) -> np.ndarray:
    """The `uncovered` patches that reach the garment through cloth: of the px 0-LINK_PX off the garment next to a
    patch, at least LINK_SHARE look like the garment (`fringe`, measured before any wall rule). A light patch of
    something else behind a dark border - the sheen on jeans under the waistband's shadow - starts 4 px off the
    shirt as cloth left out would, but nothing cloth-like joins it to the shirt."""
    if not unc.any():
        return unc
    solid = (garment > 0.5).astype(np.uint8)
    out_d = cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5)
    link = (out_d > 0) & (out_d <= LINK_PX)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(unc.astype(np.uint8), connectivity=8)
    out = np.zeros_like(unc, dtype=bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    h, w = unc.shape
    for i in range(1, n):
        x, y, bw, bh = stats[i, :4]
        x0, y0, x1, y1 = max(0, x - 4), max(0, y - 4), min(w, x + bw + 4), min(h, y + bh + 4)
        comp = cc[y0:y1, x0:x1] == i
        ring = (cv2.dilate(comp.astype(np.uint8), k) > 0) & ~comp & link[y0:y1, x0:x1]
        if not ring.any():
            continue
        if (ring & fringe[y0:y1, x0:x1]).sum() >= LINK_SHARE * ring.sum():
            out[y0:y1, x0:x1] |= comp
    return out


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


WALL_DE = 4.0      # LAB distance: a px this close to the plain wall just outside is wall seen through a gap
GAP_ROUNDS = 120   # px a wall gap is followed into the garment (the gap between a hanging arm and the body)
GAP_DEPTH = 4      # px deep at least: a 1-3 px rim of the outline is the photo's blended edge, not a gap
GAP_MIN_PX = 30
GAP_EDGE = 9.0     # LAB Sobel magnitude: a px this edgy is cloth (rib, stitch, drawn edge), never peeled as wall


def _lab_grad(photo: np.ndarray) -> np.ndarray:
    L = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    return np.sqrt(sum(cv2.Sobel(L[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(L[..., c], cv2.CV_32F, 0, 1) ** 2
                       for c in range(3)))


DARK_WALL_V = 100    # HSV V: a neutral backdrop this dark (charcoal studio) - the white garment's cloth never is
DARK_WALL_SAT = 40
DARK_WALL_DE = 12.0  # LAB distance to the dark wall outside: the white cloth (L* > 60) is far, the wall's own mottling
#                      and vignetting are not


def wall_tone(lab: np.ndarray, photo: np.ndarray, dark: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(distance of each px's LAB colour to the plain wall nearest it, the wall seeds). Seeds: not-garment px 2-8 px
    off the outline, neutral (S < 30), light (V > 140), not skin, flat (no edge): a grey / white wall; `dark`: neutral
    (S < DARK_WALL_SAT) and dark (V < DARK_WALL_V) instead, a charcoal / black backdrop. The reference is the seeds'
    colour smoothed over ~21 px and carried to every px from its nearest seed (fixed: it never drifts into the
    cloth)."""
    h, w = lab.shape
    g = (lab > 0).astype(np.uint8)
    dout = cv2.distanceTransform(1 - g, cv2.DIST_L2, 3)
    hsv = cv2.cvtColor(photo, cv2.COLOR_RGB2HSV)
    L = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    mag = np.sqrt(sum(cv2.Sobel(L[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(L[..., c], cv2.CV_32F, 0, 1) ** 2
                      for c in range(3)))
    tone = ((hsv[..., 1] < DARK_WALL_SAT) & (hsv[..., 2] < DARK_WALL_V) if dark
            else (hsv[..., 1] < 30) & (hsv[..., 2] > 140))
    seeds = (g == 0) & (dout >= 2) & (dout <= 8) & tone & ~skin(photo) & (mag < 12)
    de = np.full((h, w), 1e3, np.float32)
    if seeds.sum() < 20:
        return de, seeds
    m = seeds.astype(np.float32)
    n = cv2.boxFilter(m, -1, (21, 21), normalize=False)
    ref = np.stack([cv2.boxFilter(L[..., c] * m, -1, (21, 21), normalize=False) for c in range(3)], -1) / np.maximum(
        n, 1)[..., None]
    _, idx = cv2.distanceTransformWithLabels((~seeds).astype(np.uint8), cv2.DIST_L2, 3,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(seeds)
    table = np.zeros((int(idx.max()) + 1, 3), np.float32)
    table[idx[ys, xs]] = ref[ys, xs]
    de = np.linalg.norm(L - table[idx], axis=-1)
    return de, seeds


def wall_gaps(lab: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """Garment px that are the plain wall seen through a gap (between a hanging arm / its cuff and the body): peeled
    from the outline round by round while within WALL_DE of the wall just outside, up to GAP_ROUNDS deep. Kept only
    where it goes >= GAP_DEPTH px deep and is >= GAP_MIN_PX after a 3 px opening: the blended 1-2 px rim of every
    outline stays. On the white garment photo a grey wall and white cloth in shade are close, but the cloth's edge
    stops the peel; the gap has no edge to the wall it is part of."""
    de, seeds = wall_tone(lab, photo)
    if not seeds.any():
        return np.zeros(lab.shape, bool)
    # the wall is flat; the cloth's rib, stitches and the AI's drawn edge are not: those px stop the peel (the
    # cloth in shade next to a gap is the wall's tone on the white photo, its edge is not)
    near = (de < WALL_DE) & (_lab_grad(photo) < GAP_EDGE)
    g = (lab > 0).astype(np.uint8)
    rnd = np.zeros(lab.shape, np.int32)
    k = np.ones((3, 3), np.uint8)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for r in range(1, GAP_ROUNDS + 1):
        cut = (g > 0) & (cv2.erode(g, cross, borderType=cv2.BORDER_REPLICATE) == 0) & near
        if not cut.any():
            break
        g[cut] = 0
        rnd[cut] = r
    tot = rnd > 0
    if not tot.any():
        return tot
    op = cv2.morphologyEx(tot.astype(np.uint8), cv2.MORPH_OPEN, k)
    n, cc, st, _ = cv2.connectedComponentsWithStats(op, connectivity=8)
    out = np.zeros(lab.shape, bool)
    k5 = np.ones((5, 5), np.uint8)
    for i in range(1, n):
        mm = cc == i
        if st[i, 4] < GAP_MIN_PX or rnd[mm].max() < GAP_DEPTH:
            continue
        # a gap lies BETWEEN two pieces (an arm / its cuff and the body): the garment round it is two pieces, each
        # a fair share. A shaded patch on one piece's own outline (a sleeve's far side, a hood's top) is not one.
        ring = cv2.dilate(mm.astype(np.uint8), k5).astype(bool) & ~tot & (lab > 0)
        vals, cnt = np.unique(lab[ring], return_counts=True)
        cnt = np.sort(cnt)[::-1]
        if len(cnt) >= 2 and cnt[1] >= max(10, 0.15 * cnt.sum()):
            out |= mm
    return out


def wall_gap_zone(lab: np.ndarray, photo: np.ndarray, reach: int = 12) -> np.ndarray:
    """Not-garment px of the plain wall's tone (within WALL_DE) with two different pieces within `reach` px: the wall
    seen through a gap between an arm and the body. Not cloth left out, whatever the colour checks say."""
    de, seeds = wall_tone(lab, photo)
    cand = (lab == 0) & (de < WALL_DE)
    if not seeds.any() or not cand.any():
        return np.zeros(lab.shape, bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    count = np.zeros(lab.shape, np.uint8)
    for v in np.unique(lab[lab > 0]):
        count += cv2.dilate((lab == v).astype(np.uint8), k)
    return cand & (count >= 2)


SHADED_PIECES = ("brimunder",)  # dark by nature: a cap's brim underside lies in its own shadow, no wall


def dark_wall_in(lab: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """Garment px that are a dark neutral backdrop (charcoal / black wall, wall_tone dark): peeled from the outline
    round by round while dark, neutral and within DARK_WALL_DE of the dark wall just outside, up to GAP_ROUNDS deep;
    kept where >= GAP_DEPTH px deep and >= GAP_MIN_PX after a 3 px opening (the garment's own 1-3 px dark contour line
    stays). On the white garment photo no cloth is that dark, so - unlike a light wall's gaps - a strip along one
    piece's edge counts too (a sleeve that took in 20 px of backdrop, the dark gap between a hanging arm and the
    body). tinted_edge / wall_gaps only see a light or saturated wall."""
    de, seeds = wall_tone(lab, photo, dark=True)
    if seeds.sum() < 20:
        return np.zeros(lab.shape, bool)
    hsv = cv2.cvtColor(photo, cv2.COLOR_RGB2HSV)
    near = (de < DARK_WALL_DE) & (hsv[..., 2] < DARK_WALL_V + 20) & (hsv[..., 1] < DARK_WALL_SAT + 20)
    g = (lab > 0).astype(np.uint8)
    rnd = np.zeros(lab.shape, np.int32)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for r in range(1, GAP_ROUNDS + 1):
        cut = (g > 0) & (cv2.erode(g, cross, borderType=cv2.BORDER_REPLICATE) == 0) & near
        if not cut.any():
            break
        g[cut] = 0
        rnd[cut] = r
    tot = rnd > 0
    if not tot.any():
        return tot
    op = cv2.morphologyEx(tot.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(op, connectivity=8)
    out = np.zeros(lab.shape, bool)
    for i in range(1, n):
        mm = cc == i
        if st[i, 4] >= GAP_MIN_PX and rnd[mm].max() >= GAP_DEPTH:
            out |= mm
    # a shaded piece is dark, neutral and next to a dark backdrop: cap01front's brim underside (47k px) was flagged
    # wall_in 13k px and peeled away a bit more by every labels_apply
    from fullprint.layers import NAMES
    shaded = [NAMES.index(n) + 1 for n in SHADED_PIECES if n in NAMES]
    if shaded:
        out &= ~np.isin(lab, shaded)
    return out


def peel_dark_wall(lab: np.ndarray, photo: np.ndarray, box=None) -> np.ndarray:
    cut = dark_wall_in(lab, photo)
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


def peel_wall_gaps(lab: np.ndarray, photo: np.ndarray, box=None) -> np.ndarray:
    cut = wall_gaps(lab, photo)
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
    lab = peel_wall_gaps(peel_tinted(lab, photo, box), photo, box)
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
    return peel_wall_gaps(peel_tinted(out, photo, box), photo, box)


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


def refine_repaint(client, lab: np.ndarray, photo: np.ndarray, box, keep_outside: bool = True,
                   rules: str = "") -> tuple[np.ndarray, dict]:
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
    painted = client.edit_image(big, TILE_PROMPT.format(zoom=round(zoom, 1)) + rules)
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
                    band: int = 3, min_shift: float = 6.0, rules: str = "") -> tuple[np.ndarray, dict]:
    """The image model repaints zoomed tiles along every panel-to-panel border (border_tiles; each enlarged to
    ~1024 px, so a 1 px step on the map is ~5 px to the model); tiles that moved the borders >= `min_shift` px vote
    (merge_tiles), and only pixels within `band` px of a border, inside the garment, change panel. The outline is
    never touched and no panel the old map lacks there can appear. One image call per tile. Defaults from the 5
    gold photos (round 9, offline on the same Codex answers): 14,743 -> 11,671 errors, every photo lower."""
    t0 = time.perf_counter()
    tiles = repaint_tiles(client, lab, photo, tile, max_tiles, rules)
    out = merge_tiles(lab, tiles, band, min_shift)
    return out, {"tiles": len(border_tiles(lab, tile, max_tiles)), "calls": len(tiles),
                 "ms": round((time.perf_counter() - t0) * 1000), "changed_px": int((out != lab).sum())}


def repaint_tiles(client, lab: np.ndarray, photo: np.ndarray, tile: int = 192,
                  max_tiles: int = 24, rules: str = "") -> list[tuple[list[int], np.ndarray]]:
    """(box, the model's panel map of that box, panels named as the old map's) per border tile."""
    k = len(NAMES) + 1
    boxes = border_tiles(lab, tile, max_tiles)

    def one(box):
        x0, y0, x1, y1 = box
        crop, old = photo[y0:y1, x0:x1], lab[y0:y1, x0:x1]
        zoom = max(1.0, 1024 / max(crop.shape[:2]))
        big = Image.fromarray(crop).resize((int(crop.shape[1] * zoom), int(crop.shape[0] * zoom)), Image.LANCZOS)
        try:
            painted = client.edit_image(big, TILE_PROMPT.format(zoom=round(zoom, 1)) + rules)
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


