"""The print templates: a printer's flat layout of a garment's pieces (12000 x 6000 px, one box per piece with its
seam line), and the designs drawn on it. A design for a template is ONE image of the whole canvas; the mockup takes
each piece's part of it (its seam line's box) onto the matching piece of the photo.

A template is the STRUCTURE only. The designs are a library of their own (any number per template kind):

    <root>/print-templates/<kind>/spec.json    canvas, pieces: box, outline (seam line box), body / band / collar
    guide.png  seams.png  grid.png             the overlays (canvas / 4, transparent)
    structure.jpg                              the template drawn as a picture (piece boxes, numbered grid, seams;
                                               canvas / 2): laid on a mockup to fit it (step "Ghép template")
    <root>/print-designs/<id>.jpg              a design (the whole canvas), <id>-small.jpg its thumbnail,
    <id>.json                                  {id, kind, name, size, created}

`import_psd` splits a template PSD (AOP-<kind>-template.psd: folders DUONG MAY = the seam lines, LUOI = the numbered
grid, THIET KE MAU = a sample design, the printer's own guide layer): the structure into print-templates/<kind>/, the
sample design (if any) into the library as one design among the others.

`crops(spec, pieces)`: for the photo's pieces (F, B, L, R, collar, cuff, hem, hood, pocket) the box of the canvas each
one prints from; a piece the photo shows as its own (a hem band, the cuffs) is cut off its body's box."""
import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fullprint.psd import Psd

KIND_NAMES = {"tee": "Áo phông (T-shirt 3D)", "sweat": "Áo nỉ (Sweater 3D)", "hoodie": "Hoodie 3D",
              "cap": "Mũ lưỡi trai (Mesh Baseball Cap)"}
PARTS = ("front", "back", "lsleeve", "rsleeve", "hood", "pocket")
CAP_PIECES = ("crown", "brim", "brimunder")  # a cap's printed pieces: photo piece = template part, same name


def _rgba_over(psd: Psd, layers, stride: int) -> np.ndarray:
    """The layers stacked on a transparent canvas (bottom first): (H, W, 4) uint8."""
    H, W = len(range(0, psd.height, stride)), len(range(0, psd.width, stride))
    rgb = np.zeros((H, W, 3), np.float32)
    a = np.zeros((H, W, 1), np.float32)
    for layer in layers:
        px = psd.rgba(layer, stride)
        if not px.size:
            continue
        y0, x0 = round(layer.box[1] / stride), round(layer.box[0] / stride)
        hh, ww = min(px.shape[0], H - y0), min(px.shape[1], W - x0)
        if hh <= 0 or ww <= 0:
            continue
        pa = px[:hh, :ww, 3:].astype(np.float32) / 255
        sl = (slice(y0, y0 + hh), slice(x0, x0 + ww))
        na = pa + a[sl] * (1 - pa)
        rgb[sl] = np.where(na > 0, (px[:hh, :ww, :3] * pa + rgb[sl] * a[sl] * (1 - pa)) / np.maximum(na, 1e-6), 0)
        a[sl] = na
    return np.dstack([rgb, a * 255]).clip(0, 255).astype(np.uint8)


def seam_geometry(alpha: np.ndarray, origin: tuple[int, int]) -> dict:
    """One piece's seam lines (a dashed drawing, `alpha` of its box at full resolution, the box at `origin` x, y) as
    canvas px boxes [x, y, w, h]: outline (the main closed line), body (above a band line across its bottom: a cuff /
    hem rib), band (or None), collar (a separate small strip above it, or None) and the outline polygon."""
    ox, oy = origin
    m = (alpha > 40).astype(np.uint8)
    if not m.any():
        raise ValueError("no seam line")
    k = 61  # dashes joined into lines (the printers draw 48 px dashes, 24 px gaps, 12 px thick)
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, cc, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    order = sorted(range(1, n), key=lambda i: -st[i, cv2.CC_STAT_WIDTH] * st[i, cv2.CC_STAT_HEIGHT])
    main = order[0]
    x, y, w, h = (int(v) for v in st[main, :4])
    line = cc == main
    # the inside of the closed line: what the outside (flood from the box's border) does not reach
    pad = np.pad(line.astype(np.uint8), 1)
    flood = pad.copy()
    cv2.floodFill(flood, None, (0, 0), 2)
    region = (flood[1:-1, 1:-1] != 2)
    cnts, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    poly = cv2.approxPolyDP(cnt, max(2.0, 0.002 * cv2.arcLength(cnt, True)), True)[:, 0]
    # a band: a line across (most of the outline's width) in its bottom third
    band_y = None
    for yy in range(y + h - 1 - max(3, h // 40), y + int(h * 0.66), -1):
        cols = np.nonzero(region[yy])[0]
        if len(cols) < 2:
            continue
        span = cols.max() - cols.min()
        if span > 0.3 * w and closed[yy, cols.min():cols.max() + 1].mean() > 0.8:
            band_y = yy
            break
    out = {"outline": [x + ox, y + oy, w, h], "body": [x + ox, y + oy, w, h], "band": None, "collar": None,
           "polygon": [[int(px) + ox, int(py) + oy] for px, py in poly]}
    if band_y is not None:
        out["body"] = [x + ox, y + oy, w, band_y - y]
        out["band"] = [x + ox, band_y + oy, w, y + h - band_y]
    for i in order[1:]:  # a strip above the outline, much smaller: the collar rib's print
        cx, cy, cw, ch = (int(v) for v in st[i, :4])
        if cy + ch <= y + h * 0.1 and cw * ch < w * h * 0.1 and cw > 3 * ch:
            out["collar"] = [cx + ox, cy + oy, cw, ch]
            break
    return out


def import_psd(psd_path: str | Path, root: str | Path, kind: str | None = None) -> dict:
    """Split one template PSD into <root>/print-templates/<kind>/ (see the module doc). Returns its spec."""
    psd = Psd(psd_path)
    if kind is None:
        m = re.search(r"aop-(\w+)-template", Path(psd_path).name, re.I)
        kind = (m.group(1) if m else Path(psd_path).stem).lower()
    out = Path(root) / "print-templates" / kind
    out.mkdir(parents=True, exist_ok=True)

    def group(prefix):
        return [layer for layer in psd.layers if not layer.is_folder and layer.group and
                layer.group[0].upper().startswith(prefix)]

    seam_layers, grid_layers, design_layers = group("DUONG MAY"), group("LUOI"), group("THIET KE MAU")
    pieces = {}
    for layer in seam_layers:
        part = layer.name.split("-")[-1].strip().lower()
        if part not in PARTS:
            continue
        geo = seam_geometry(psd.rgba(layer, 1)[..., 3], (layer.box[0], layer.box[1]))
        l, t, r, b = layer.box
        pieces[part] = {"box": [l, t, r - l, b - t], **geo}
    if not pieces:
        raise ValueError(f"{Path(psd_path).name}: no 'duong may - <piece>' layers")
    guide = [layer for layer in psd.layers if not layer.is_folder and layer.name.upper().startswith("TEMPLATE")]
    bottom_first = lambda ls: list(reversed(ls))  # noqa: E731  (psd.layers runs top first)
    Image.fromarray(_rgba_over(psd, bottom_first(seam_layers), 4), "RGBA").save(out / "seams.png", optimize=True)
    Image.fromarray(_rgba_over(psd, bottom_first(grid_layers), 4), "RGBA").save(out / "grid.png", optimize=True)
    if guide:
        Image.fromarray(_rgba_over(psd, guide, 4), "RGBA").save(out / "guide.png", optimize=True)
    files = ["seams.png", "grid.png"] + (["guide.png"] if guide else []) + ["structure.jpg"]
    # the structure as a picture: light boxes, the numbered grid, the seams - what step "Ghép template" lays on a photo
    st = np.full((len(range(0, psd.height, 2)), len(range(0, psd.width, 2)), 3), 255, np.uint8)
    for part in pieces.values():
        x, y, w, h = (v // 2 for v in part["box"])
        st[y:y + h, x:x + w] = 225
    for layers in (grid_layers, seam_layers):
        ov = _rgba_over(psd, bottom_first(layers), 2)
        a = ov[..., 3:].astype(np.float32) / 255
        st = (st * (1 - a) + ov[..., :3] * a + 0.5).astype(np.uint8)
    Image.fromarray(st).save(out / "structure.jpg", quality=90)
    for old in ("sample.jpg", "sample-small.jpg"):  # an earlier import kept the sample inside the template
        (out / old).unlink(missing_ok=True)
    if design_layers:
        sample = Image.fromarray(psd.composite(bottom_first(design_layers), 1))
        save_design(root, kind, f"Mẫu trong PSD ({Path(psd_path).stem})", sample, design_id=f"{kind}-psd-sample")
    spec = {"kind": kind, "name": KIND_NAMES.get(kind, kind), "canvas": [psd.width, psd.height],
            "source": Path(psd_path).name, "pieces": pieces, "files": files}
    (out / "spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1))
    return spec


OUTLINE_KINDS = {  # templates given as a flat PNG (each piece an opaque shape, its seam a green line round it):
    # the piece names left to right once turned upright (`turn` quarter turns clockwise), and the canvas px per file px
    "cap": {"turn": 1, "scale": 3, "pieces": ("brimunder", "brim", "crown")},
}


def import_outline_png(png_path: str | Path, root: str | Path, kind: str) -> dict:
    """A print template drawn as a flat PNG (the cap's "size area.png": the crown's front panel, the brim's top and
    its underside, each an opaque white shape with a green seam line, logos / "up" / "down" notes inside) ->
    <root>/print-templates/<kind>/ like import_psd: spec.json (each piece's box, outline and polygon), seams.png,
    grid.png (empty: the PNG has no numbered grid) and structure.jpg. Turned upright so a design dropped on a piece
    reads the right way up (the printer's file is the same pieces a quarter turn round)."""
    cfg = OUTLINE_KINDS[kind]
    im = Image.open(png_path).convert("RGBA")
    a = np.rot90(np.asarray(im), -cfg["turn"])
    k = int(cfg["scale"])
    a = np.ascontiguousarray(a.repeat(k, 0).repeat(k, 1)) if k > 1 else np.ascontiguousarray(a)
    H, W = a.shape[:2]
    shape = (a[..., 3] > 0).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(shape, connectivity=8)
    big = sorted(range(1, n), key=lambda i: -st[i, cv2.CC_STAT_AREA])[:len(cfg["pieces"])]
    if len(big) < len(cfg["pieces"]):
        raise ValueError(f"{Path(png_path).name}: {len(big)} shapes, {len(cfg['pieces'])} pieces expected")
    big.sort(key=lambda i: st[i, cv2.CC_STAT_LEFT])
    pieces = {}
    for name, i in zip(cfg["pieces"], big):
        m = (cc == i).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        poly = cv2.approxPolyDP(cnt, 1.5 * k, True)[:, 0]  # the curves kept (a coarser one bends at corners)
        x, y, w, h = (int(v) for v in cv2.boundingRect(cnt))
        pieces[name] = {"box": [x, y, w, h], "outline": [x, y, w, h], "body": [x, y, w, h], "band": None,
                        "collar": None, "polygon": [[int(px), int(py)] for px, py in poly]}
    out = Path(root) / "print-templates" / kind
    out.mkdir(parents=True, exist_ok=True)
    # the seams as the PSD templates draw them (green lines, transparent elsewhere), at a quarter of the canvas
    # the seam drawn as the PSD templates do (a 12 px line on each piece's rim): the PNG's own green line is 1 px,
    # broken up at a quarter of the canvas, and its green notes inside ("up" / "down") are no seam
    lm = np.zeros((H, W), np.uint8)
    for part in pieces.values():
        cv2.polylines(lm, [np.asarray(part["polygon"], np.int32)], True, 1, 12)
    line = lm > 0
    sm = np.zeros((H, W, 4), np.uint8)
    sm[line] = (40, 170, 60, 255)
    Image.fromarray(sm[::4, ::4], "RGBA").save(out / "seams.png", optimize=True)
    Image.new("RGBA", (len(range(0, W, 4)), len(range(0, H, 4)))).save(out / "grid.png", optimize=True)
    st_ = np.full((H, W, 3), 255, np.uint8)
    for part in pieces.values():
        x, y, w, h = part["box"]
        st_[y:y + h, x:x + w] = 225
    st_[shape > 0] = 245
    st_[line] = (40, 170, 60)
    Image.fromarray(st_[::2, ::2]).save(out / "structure.jpg", quality=90)
    for old in ("sample.jpg", "sample-small.jpg", NUMBERED):
        (out / old).unlink(missing_ok=True)
    spec = {"kind": kind, "name": KIND_NAMES.get(kind, kind), "canvas": [W, H], "source": Path(png_path).name,
            "turn": cfg["turn"], "pieces": pieces, "files": ["seams.png", "grid.png", "structure.jpg"]}
    (out / "spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1))
    return spec


def guess_kind(pieces: list[str]) -> str:
    """The print template a photo's pieces most likely are: a hood -> hoodie, cuffs / hem ribs -> sweat, else tee."""
    base = {_base(p) for p in pieces}
    if base & set(CAP_PIECES):
        return "cap"
    if "hood" in base or "pocket" in base:
        return "hoodie"
    if "cuff" in base or "hem" in base:
        return "sweat"
    return "tee"


def _base(piece: str) -> str | None:
    if piece in ("F", "B", "L", "R", "collar", "cuff", "hem", "hood", "pocket") + CAP_PIECES:
        return piece
    if piece.startswith("cuff"):
        return "cuff"
    m = re.fullmatch(r"([LRFB])\d+", piece)
    return m.group(1) if m else None


def _strip(box, frac: float, where: str):
    x, y, w, h = box
    s = max(1, round(h * frac))
    return [x, y, w, s] if where == "top" else [x, y + h - s, w, s]


PART_OF = {"F": "front", "B": "back", "L": "lsleeve", "R": "rsleeve", **{k: k for k in CAP_PIECES}}


def piece_files(spec: dict, design: Image.Image, pieces: list[str]) -> list[tuple[str, Image.Image, list[int]]]:
    """The print files of a whole-canvas design (printFile): for each photo piece the template has a place for, the
    design inside the template's cut line - the whole flat piece at the design image's own resolution (a body or
    sleeve cut by its outline; a band, the collar: their box), transparent outside. Nothing comes from the photo:
    parts hidden in it (under an arm, the back half of a sleeve) are printed too. [(piece, RGBA, box canvas px)]."""
    W, H = spec["canvas"]
    img = design.convert("RGBA")
    sx, sy = img.width / W, img.height / H
    out = []
    for p, (x, y, w, h) in crops(spec, pieces).items():
        x0, y0 = int(np.floor(x * sx)), int(np.floor(y * sy))
        x1, y1 = int(np.ceil((x + w) * sx)), int(np.ceil((y + h) * sy))
        tile = img.crop((x0, y0, x1, y1))
        part = spec["pieces"].get(PART_OF.get(_base(p), ""))
        if part and part.get("polygon"):
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            poly = (np.asarray(part["polygon"], np.float64) * (sx, sy) - (x0, y0)) * 4
            cv2.fillPoly(m, [np.rint(poly).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=2)
            a = np.asarray(tile)[..., 3].astype(np.uint16) * m // 255
            tile.putalpha(Image.fromarray(a.astype(np.uint8)))
        out.append((p, tile, [int(x), int(y), int(w), int(h)]))
    return out


def crops(spec: dict, pieces: list[str]) -> dict[str, list[int]]:
    """{photo piece: [x, y, w, h] canvas px} for the pieces the template has a place for."""
    P = spec["pieces"]
    base = {p: _base(p) for p in pieces}
    has = set(base.values())
    out = {}
    for p, b in base.items():
        box = None
        if b in ("F", "B"):
            part = P.get("front" if b == "F" else "back") or P.get("front")
            if part:
                box = part["body"] if "hem" in has and part.get("band") else part["outline"]
        elif b in ("L", "R"):
            part = P.get("lsleeve" if b == "L" else "rsleeve") or P.get("lsleeve") or P.get("rsleeve")
            if part:
                box = part["body"] if "cuff" in has and part.get("band") else part["outline"]
        elif b == "cuff":
            side = "rsleeve" if p.endswith("R") else "lsleeve"
            part = P.get(side) or P.get("lsleeve")
            if part:
                box = part.get("band") or _strip(part["outline"], 0.12, "bottom")
        elif b == "hem":
            part = P.get("front")
            if part:
                box = part.get("band") or _strip(part["outline"], 0.1, "bottom")
        elif b == "collar":
            part = P.get("front") or {}
            box = part.get("collar") or (P.get("back") or {}).get("collar")
            if box is None and P.get("hood"):
                box = _strip(P["hood"]["outline"], 0.15, "bottom")
            if box is None and part:
                box = _strip(part["outline"], 0.06, "top")
        elif b in ("hood", "pocket") + CAP_PIECES and P.get(b):
            box = P[b]["outline"]
        if box:
            out[p] = [int(v) for v in box]
    return out


NUMBERED = "numbered.jpg"  # a stand-in design: small numbered squares in each piece's box (step 3's preview)
NUMBER_CELL = 300          # canvas px per square (the printer's own numbered grid is 500)
NUMBER_PREFIX = {"front": "F", "back": "B", "lsleeve": "LS", "rsleeve": "RS", "hood": "H", "pocket": "P",
                 "crown": "CR", "brim": "BR", "brimunder": "BU"}
NUMBER_TINTS = {  # each piece its own colour (two tints, checked), so neighbours never look alike
    "front": ((198, 220, 255), (236, 244, 255)), "back": ((255, 214, 176), (255, 240, 226)),
    "lsleeve": ((190, 236, 196), (232, 249, 234)), "rsleeve": ((226, 204, 250), (244, 236, 254)),
    "hood": ((178, 232, 232), (228, 248, 248)), "pocket": ((252, 236, 160), (254, 248, 222)),
    "crown": ((198, 220, 255), (236, 244, 255)), "brim": ((255, 214, 176), (255, 240, 226)),
    "brimunder": ((190, 236, 196), (232, 249, 234)),
    "collar": ((255, 196, 214), (255, 232, 240)), "band": ((210, 210, 210), (240, 240, 240)),
}
_FONT = ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf")


NUMBERED_SINCE = 1796714291  # numbered.jpg made before this (overlapping boxes painted over) is made again


def numbered_design(d: Path, spec: dict, cell: int = NUMBER_CELL) -> Path:
    """A check of numbered squares (F1, F2, ... per piece box, row by row from its corner) under the template's
    seams, at half the canvas: shows how the template lies on the photo. Made once, remade when spec.json changes."""
    from PIL import ImageDraw, ImageFont

    out = d / NUMBERED
    if out.is_file() and out.stat().st_mtime >= max((d / "spec.json").stat().st_mtime, NUMBERED_SINCE):
        return out
    W, H = spec["canvas"]
    sc = 0.5
    im = Image.new("RGB", (round(W * sc), round(H * sc)), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    c = cell * sc
    font = None
    for f in _FONT:
        try:
            font = ImageFont.truetype(f, int(c * 0.26))
            break
        except OSError:
            continue
    font = font or ImageFont.load_default(int(c * 0.26))
    def squares(box, tints, pre, line, dr=dr):
        x, y, w, h = (v * sc for v in box)
        cols, rows = int(np.ceil(w / c)), int(np.ceil(h / c))
        for j in range(rows):
            for i in range(cols):
                x0, y0 = x + i * c, y + j * c
                x1, y1 = min(x0 + c, x + w), min(y0 + c, y + h)
                dr.rectangle([x0, y0, x1, y1], fill=tints[(i + j) % 2], outline=line, width=2)
                if x1 - x0 > c * 0.5 and y1 - y0 > c * 0.4:
                    dr.text(((x0 + x1) / 2, (y0 + y1) / 2), f"{pre}{j * cols + i + 1}", fill=(30, 30, 30), font=font,
                            anchor="mm", stroke_width=max(1, int(c * 0.02)), stroke_fill=(255, 255, 255))

    def darker(t):
        return tuple(int(v * 0.55) for v in t[0])

    def paint(name, part, dr):
        tints = NUMBER_TINTS.get(name, NUMBER_TINTS["front"])
        squares(part["box"], tints, NUMBER_PREFIX.get(name, name[:1].upper()), darker(tints), dr)
        for sub, pre in (("collar", "C"), ("band", "BO")):  # the ribs inside the box: their own colour on top
            if part.get(sub):
                squares(part[sub], NUMBER_TINTS[sub], pre, darker(NUMBER_TINTS[sub]), dr)

    for name, part in spec["pieces"].items():
        paint(name, part, dr)
    # boxes that overlap (the cap's crown box reaches over the brim's right tip): inside its own outline a piece shows
    # its own squares, not the next piece's (BR8..BR44 were printed as crown squares on the brim's tip)
    boxes = {n: [v * sc for v in p["box"]] for n, p in spec["pieces"].items()}
    for name, part in spec["pieces"].items():
        poly = part.get("polygon")
        if not poly:
            continue
        others = Image.new("L", im.size, 0)
        od = ImageDraw.Draw(others)
        for n2, (x, y, w, h) in boxes.items():
            if n2 != name:
                od.rectangle([x, y, x + w, y + h], fill=255)
        mine = Image.new("L", im.size, 0)
        ImageDraw.Draw(mine).polygon([(px * sc, py * sc) for px, py in poly], fill=255)
        mask = Image.fromarray(np.minimum(np.asarray(mine), np.asarray(others)))
        if not mask.getbbox():
            continue
        own = Image.new("RGB", im.size, (255, 255, 255))
        paint(name, part, ImageDraw.Draw(own))
        im.paste(own, (0, 0), mask)
    seams = d / "seams.png"
    if seams.is_file():  # the seams on top (green dashes, red cut lines)
        s_ = Image.open(seams).convert("RGBA").resize(im.size, Image.BILINEAR)
        im = Image.alpha_composite(im.convert("RGBA"), s_).convert("RGB")
    im.save(out, quality=90)
    return out


def load_spec(root: str | Path, kind: str) -> dict | None:
    f = Path(root) / "print-templates" / kind / "spec.json"
    return json.loads(f.read_text()) if f.is_file() else None


def list_specs(root: str | Path) -> list[dict]:
    d = Path(root) / "print-templates"
    order = {k: i for i, k in enumerate(KIND_NAMES)}
    specs = [json.loads(f.read_text()) for f in d.glob("*/spec.json")] if d.is_dir() else []
    return sorted(specs, key=lambda s: (order.get(s["kind"], 99), s["kind"]))


# --- the design library -------------------------------------------------------------------------------------------------
DESIGN_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


def _designs(root) -> Path:
    d = Path(root) / "print-designs"
    d.mkdir(parents=True, exist_ok=True)
    return d


SUB_BOXES = ("collar", "band")  # boxes inside a piece's box: its ribs (slot "<part>.collar", "<part>.band")


def design_slots(spec: dict) -> dict[str, list[float]]:
    """{slot: [x, y, w, h] canvas px} where a design takes one image per piece: each part's box, then its ribs."""
    rank = {k: i for i, k in enumerate(NUMBER_PREFIX)}  # front, back, sleeves, hood, pocket
    parts = sorted(spec["pieces"].items(), key=lambda kv: rank.get(kv[0], 99))
    out = {}
    for name, part in parts:
        out[name] = list(part["box"])
    for name, part in parts:
        for sub in SUB_BOXES:
            if part.get(sub):
                out[f"{name}.{sub}"] = list(part[sub])
    return out


def _place(p) -> tuple[float, float, float, float]:
    """A piece image's placement in its box: (x, y) its centre's offset from the box centre in box widths / heights,
    s its scale over cover-fit, r degrees clockwise. Missing = (0, 0, 1, 0): covers the box, centred."""
    p = p or {}
    f = lambda k, d: float(p.get(k, d)) if isinstance(p.get(k, d), (int, float)) else d
    return f("x", 0.0), f("y", 0.0), max(0.01, f("s", 1.0)), f("r", 0.0)


def place_image(im: Image.Image, w: int, h: int, place=None) -> Image.Image:
    """`im` laid in a w x h box by `place` (see _place), white where it does not reach."""
    import math

    x, y, s, r = _place(place)
    im = im.convert("RGB")
    k = max(w / im.width, h / im.height) * s
    f = min(1.0, 2 * k)  # shrink a big image first: the affine below samples, it does not average
    if f < 1:
        im = im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.LANCZOS)
        k = max(w / im.width, h / im.height) * s
    cx, cy = w / 2 + x * w, h / 2 + y * h
    c, sn = math.cos(math.radians(r)), math.sin(math.radians(r))
    # output (u, v) -> source: S/2 + R(-r) (p - C) / k
    a, b, d, e = c / k, sn / k, -sn / k, c / k
    data = (a, b, im.width / 2 - a * cx - b * cy, d, e, im.height / 2 - d * cx - e * cy)
    return im.transform((w, h), Image.AFFINE, data, resample=Image.BICUBIC, fillcolor=(255, 255, 255))


def compose_design(spec: dict, images: dict[str, Image.Image], place: dict | None = None) -> Image.Image:
    """The template's whole canvas from one image per slot, each laid in its box (`place[slot]`, default: cover,
    centred). The ribs (collar, band) are pieces of their own: the body's image never shows in them; white where a
    slot has no image."""
    W, H = spec["canvas"]
    place = place or {}
    out = Image.new("RGB", (W, H), (255, 255, 255))
    slots = design_slots(spec)
    for slot, (x, y, w, h) in slots.items():
        im = images.get(slot)
        if im is not None:
            out.paste(place_image(im, round(w), round(h), place.get(slot)), (round(x), round(y)))
        elif "." in slot:  # an empty rib: blank, not the body under it
            out.paste((255, 255, 255), (round(x), round(y), round(x + w), round(y + h)))
    return out


def design_piece_file(root, design_id: str, slot: str) -> Path | None:
    if not DESIGN_ID.fullmatch(design_id or "") or not re.fullmatch(r"[a-z]+(\.[a-z]+)?", slot or ""):
        return None
    f = Path(root) / "print-designs" / f"{design_id}-pieces" / f"{slot}.jpg"
    return f if f.is_file() else None


def save_design(root, kind: str, name: str, image: Image.Image, design_id: str | None = None,
                pieces: dict[str, Image.Image] | None = None, place: dict | None = None) -> dict:
    """A design (an image of the template's whole canvas) into the library: full size JPEG + a thumbnail."""
    import time
    import uuid

    design_id = design_id or uuid.uuid4().hex[:12]
    if not DESIGN_ID.fullmatch(design_id):
        raise ValueError("design id: a-z 0-9 -")
    d = _designs(root)
    rgb = image.convert("RGB")
    rgb.save(d / f"{design_id}.jpg", quality=92)
    small = rgb.copy()
    small.thumbnail((1500, 1500))
    small.save(d / f"{design_id}-small.jpg", quality=85)
    meta = {"id": design_id, "kind": kind, "name": name or design_id, "size": list(rgb.size), "created": time.time()}
    if pieces:  # the images it was made of, one per slot, to edit it later
        pd = d / f"{design_id}-pieces"
        pd.mkdir(exist_ok=True)
        for slot, im in pieces.items():
            im = im.convert("RGB")
            im.thumbnail((3000, 3000))
            im.save(pd / f"{slot}.jpg", quality=92)
        meta["pieces"] = sorted(pieces)
        if place:
            meta["place"] = {k: v for k, v in place.items() if k in pieces}
    (d / f"{design_id}.json").write_text(json.dumps(meta, ensure_ascii=False))
    return meta


def list_designs(root, kind: str | None = None) -> list[dict]:
    d = Path(root) / "print-designs"
    out = [json.loads(f.read_text()) for f in d.glob("*.json")] if d.is_dir() else []
    return sorted((m for m in out if not kind or m.get("kind") == kind), key=lambda m: -m.get("created", 0))


def design_file(root, design_id: str, small: bool = False) -> Path | None:
    if not DESIGN_ID.fullmatch(design_id or ""):
        return None
    f = Path(root) / "print-designs" / f"{design_id}{'-small' if small else ''}.jpg"
    return f if f.is_file() else None


def delete_design(root, design_id: str) -> bool:
    if not design_file(root, design_id):
        return False
    for suffix in (".jpg", "-small.jpg", ".json"):
        (Path(root) / "print-designs" / f"{design_id}{suffix}").unlink(missing_ok=True)
    import shutil
    shutil.rmtree(Path(root) / "print-designs" / f"{design_id}-pieces", ignore_errors=True)
    return True


# --- fitting a template piece onto a photo piece ------------------------------------------------------------------------
# What of a flat sleeve a photo shows (layer.visibleSpan overrides; sleeve_span from how the arm is turned). The
# sleeve's centre line (0.5) is the arm's outer line; wrapped round the arm into a tube, the camera sees half of it.
# Front view (default): the half from the centre line to the underarm seam on the body's side - the left sleeve
# (on the image's right) its left half, the right sleeve its right half (seen on b9b86f833b35: the centre line
# then lies on both arms' outer outline; the middle half put it down the middle of the arm, the other halves on
# the inner outline).
VISIBLE = {"L": (0.0, 0.5), "R": (0.5, 1.0)}
SLEEVE_TURNS = {"front": 0.0, "3/4": 0.5, "side": 1.0, "back": 2.0}


def sleeve_span(piece: str, turn: float) -> tuple[float, float]:
    """The visible half of a sleeve turned `turn`: 0 the front view, 1 side-on (the arm's outer side to the camera:
    the middle half), 2 the back view; in between for a 3/4 view."""
    t = min(max(float(turn), 0.0), 2.0)
    return (0.25 * t, 0.5 + 0.25 * t) if piece == "L" else (0.5 - 0.25 * t, 1.0 - 0.25 * t)


def span(vis) -> tuple[float, float]:
    """A visible part across a flat piece as (lo, hi) fractions of its width: a number = that much of the middle,
    a pair = from lo to hi (a sleeve turned: the half from its centre line - the arm's outer line - to one side)."""
    if vis is None:
        return 0.0, 1.0
    if isinstance(vis, (int, float)):
        v = float(vis)
        return (1 - v) / 2, (1 + v) / 2
    lo, hi = (float(x) for x in vis)
    return lo, hi


def visible_span(piece: str, layer=None, layers=()) -> tuple[float, float]:
    """What of the template piece shows on a photo piece: the layer's own `visibleSpan`, a cuff its sleeve's,
    else the default (VISIBLE for a sleeve, BAND_VISIBLE for a cuff, all of anything else)."""
    if layer is not None and getattr(layer, "visibleSpan", None):
        return span(layer.visibleSpan)
    b = _base(piece)
    if b == "cuff":
        side = "L" if piece.endswith("L") else "R" if piece.endswith("R") else None
        sl = next((x for x in layers if x.piece == side), None)
        if sl is not None and getattr(sl, "visibleSpan", None):
            return span(sl.visibleSpan)
        return span(_default_vis(side, layers) if side else BAND_VISIBLE.get(b, 1.0))  # as its sleeve
    return span(_default_vis(piece, layers))


def _default_vis(piece: str, layers=()):
    """A sleeve's default visible half: the front view's (VISIBLE), the back view's when the photo shows the back
    body B and no front F (sleeve_view sets any other turn)."""
    if piece not in VISIBLE:
        return 1.0
    bases = {_base(x.piece) for x in layers or ()}
    return sleeve_span(piece, SLEEVE_TURNS["back"]) if "B" in bases and "F" not in bases else VISIBLE[piece]
FIT_PIECES = ("F", "B", "L", "R", "pocket") + CAP_PIECES
# the template part whose seam outline a piece is fitted to (a pocket: its own outline - a kangaroo pocket's slanted
# top corners; laid as a box they printed past the pocket by ~40 px). The ribs and the hood keep their box.
FIT_PART = {"F": "front", "B": "back", "L": "lsleeve", "R": "rsleeve", "pocket": "pocket", **{k: k for k in CAP_PIECES}}


def _robust_fit(prof: np.ndarray, deg: int, inward: int) -> np.ndarray:
    """A low-order polynomial through an outline's ends, refitted without the points that stray: a hand or a fold
    cuts the cloth's edge inward (`inward` +1: larger values are inward, -1: smaller), a stray pixel juts out."""
    x = np.linspace(-1, 1, len(prof))
    keep = np.ones(len(prof), bool)
    for _ in range(4):
        c = np.polyfit(x[keep], prof[keep], deg)
        r = (prof - np.polyval(c, x)) * inward
        mad = np.median(np.abs(r[keep])) * 1.4826 + 0.5
        keep = (r < 1.5 * mad) & (r > -3.0 * mad)
        if keep.sum() < deg + 3:
            break
    return np.polyval(c, x)


def _profiles(mask: np.ndarray, deg_side: int = 2, deg_top: int = 4):
    """Per row: left / right ends; per column: top / bottom ends - each a smooth curve (robust polynomial), so a
    hand over the edge, a fold or a ragged pixel does not bend the fit."""
    def ends(m, deg):
        has = m.any(1)
        idx = np.arange(m.shape[1])
        rows = np.nonzero(has)[0]
        if len(rows) < deg + 3:
            return None
        lo = np.where(m[rows], idx, 10 ** 6).min(1).astype(np.float64)
        hi = (np.where(m[rows], idx, -1).max(1) + 1).astype(np.float64)
        flo, fhi = _robust_fit(lo, deg, +1), _robust_fit(hi, deg, -1)
        full = np.arange(m.shape[0])
        return np.interp(full, rows, flo), np.interp(full, rows, fhi)
    rows, cols = ends(mask, deg_side), ends(mask.T, deg_top)
    return None if rows is None or cols is None else (rows, cols)


# How much a piece is also fitted down its columns (template top / bottom onto the piece's): a sleeve's cap curve
# onto its armhole, its straight cuff end onto the slanted cuff seam (fitted across only, the top rows met in one
# point at the shoulder and the last row was squeezed into a wedge). The body stays across only (down too bent its
# rows into waves along the neckline and the hem).
VFIT: dict = {}  # tried on the sleeves (2026-12-03): worse - a bent arm's flat outline does not match by columns


def _fit_profiles(polygon, box, uv: np.ndarray, tris: np.ndarray, piece: str, n: int = 256, vis=None,
                  with_cols: bool = False):
    """Per row of an n x n lattice: the flat piece's left / right ends (Lr, Rr) and the template seam outline's
    (Lt, Rt; a sleeve: its visible part, `vis` - see span(); default VISIBLE). `with_cols`: also per column the
    piece's top / bottom ends (Tr, Br) and the template's (Tt, Bt) - ((Lr, Rr, Lt, Rt), (Tr, Br, Tt, Bt)). None
    when either outline is unusable."""
    bx, by, bw, bh = box
    lo, hi = uv.min(0), uv.max(0)
    if np.any(hi - lo < 1e-6) or not polygon:
        return None
    rest = np.zeros((n, n), np.uint8)
    pts = np.rint((uv - lo) / (hi - lo) * (n - 1) * 4).astype(np.int32)
    for a, b, c in tris:
        cv2.fillConvexPoly(rest, pts[[a, b, c]], 1, shift=2)
    tmpl = np.zeros((n, n), np.uint8)
    poly = (np.asarray(polygon, np.float64) - (bx, by)) / (bw, bh) * (n - 1)
    cv2.fillPoly(tmpl, [np.rint(poly * 4).astype(np.int32)], 1, shift=2)
    if rest.sum() < 0.1 * n * n or tmpl.sum() < 0.1 * n * n:
        return None
    pr, pt = _profiles(rest > 0), _profiles(tmpl > 0)
    if pr is None or pt is None:
        return None
    (Lr, Rr), (Tr, Br) = pr
    (Lt, Rt), (Tt, Bt) = pt
    a, z = span(VISIBLE.get(piece, 1.0) if vis is None else vis)
    if (a, z) != (0.0, 1.0):  # the visible part of each row of the flat piece
        Lt, Rt = Lt + (Rt - Lt) * a, Lt + (Rt - Lt) * z
    if with_cols:
        return (Lr, Rr, Lt, Rt), (Tr, Br, Tt, Bt)
    return Lr, Rr, Lt, Rt


def _forward(x: np.ndarray, y: np.ndarray, rows, cols, w: float):
    """Flat piece (rest, n-space px) -> template (n-space px): across each row end to end onto the seam's row
    ends; with `w` > 0 also down each column, top to bottom onto the template's (two passes, so the row taken
    across is the template row the point lands on)."""
    Lr, Rr, Lt, Rt = rows
    s = (x + 0.5 - _at(Lr, y)) / np.maximum(_at(Rr, y) - _at(Lr, y), 1)
    xt = _at(Lt, y) + s * (_at(Rt, y) - _at(Lt, y)) - 0.5
    if not w or cols is None:
        return xt, y
    Tr, Br, Tt, Bt = cols
    v = (y + 0.5 - _at(Tr, x)) / np.maximum(_at(Br, x) - _at(Tr, x), 1)
    yt = y
    for _ in range(2):
        yv = _at(Tt, xt) + v * (_at(Bt, xt) - _at(Tt, xt)) - 0.5
        yt = y + w * (yv - y)
        xt = _at(Lt, yt) + s * (_at(Rt, yt) - _at(Lt, yt)) - 0.5
    return xt, yt


def _at(prof, q):
    return np.interp(q, np.arange(len(prof)), prof)


def fit_map(polygon, box, uv: np.ndarray, tris: np.ndarray, piece: str, grid: int = 48, n: int = 256, vis=None):
    """Where each point of a photo piece's flat uv (0..1 of its rest box, a grid x grid lattice) takes the design
    from: (grid, grid, 2) canvas px. The piece's flat outline (its mesh's rest triangles) is matched to the template
    piece's seam outline (`polygon`, canvas px, inside `box` x, y, w, h) row by row: its left / right ends (smooth
    curves, robust to a hand over the edge) to the seam's - the side seams along the body's sides, a sleeve's front
    half on the sleeve seen. None when either outline is unusable (the box is then mapped whole)."""
    w = VFIT.get(piece, 0.0)
    prof = _fit_profiles(polygon, box, uv, tris, piece, n, vis, with_cols=True)
    if prof is None:
        return None
    (Lr, Rr, Lt, Rt), cols = prof
    bx, by, bw, bh = box
    g = np.linspace(0, 1, grid)
    x = np.broadcast_to(g[None, :] * (n - 1), (grid, grid)).copy()
    y = np.broadcast_to(g[:, None] * (n - 1), (grid, grid)).copy()
    if w:
        xt, yt = _forward(x, y, (Lr, Rr, Lt, Rt), cols, w)
        return np.stack([bx + xt / (n - 1) * bw, by + yt / (n - 1) * bh], -1)
    # across only: each row of the piece, end to end, onto the same row of the seam outline (a sleeve: its middle).
    # Down, the boxes already match (shoulder / neck to hem): fitting each column's ends too bent the rows into
    # waves following the neckline and the hem, which cloth does not do.
    s = (x + 0.5 - _at(Lr, y)) / np.maximum(_at(Rr, y) - _at(Lr, y), 1)
    xt, yt = _at(Lt, y) + s * (_at(Rt, y) - _at(Lt, y)) - 0.5, y
    return np.stack([bx + xt / (n - 1) * bw, by + yt / (n - 1) * bh], -1)


def fit_inverse(polygon, box, uv: np.ndarray, tris: np.ndarray, piece: str, st: np.ndarray, n: int = 256,
                vis=None):
    """fit_map backwards: (k, 2) template fractions of `box` -> the piece's uv (0..1 of its rest box; past 0..1
    outside the piece). Without a usable outline the box is the piece's uv as is."""
    st = np.asarray(st, np.float64)
    w = VFIT.get(piece, 0.0)
    prof = _fit_profiles(polygon, box, uv, tris, piece, n, vis, with_cols=True)
    if prof is None:
        return st.copy()
    (Lr, Rr, Lt, Rt), cols = prof
    if w:  # no closed form: the forward map sampled densely (past the piece too), interpolated backwards
        from scipy.interpolate import LinearNDInterpolator
        g = np.linspace(-0.35, 1.35, 120) * (n - 1)
        X, Y = np.meshgrid(g, g)
        xt, yt = _forward(X.ravel(), Y.ravel(), (Lr, Rr, Lt, Rt), cols, w)
        back = LinearNDInterpolator(np.c_[xt, yt], np.c_[X.ravel(), Y.ravel()])(st * (n - 1))
        miss = np.isnan(back[:, 0])
        out = back / (n - 1)
        if miss.any():  # far outside: across only
            y0 = np.clip(st[miss, 1], 0, 1) * (n - 1)
            s0 = (st[miss, 0] * (n - 1) + 0.5 - _at(Lt, y0)) / np.maximum(_at(Rt, y0) - _at(Lt, y0), 1)
            out[miss, 0] = (_at(Lr, y0) + s0 * (_at(Rr, y0) - _at(Lr, y0)) - 0.5) / (n - 1)
            out[miss, 1] = st[miss, 1]
        return out
    y = np.clip(st[:, 1], 0, 1) * (n - 1)
    xt = st[:, 0] * (n - 1)
    s = (xt + 0.5 - _at(Lt, y)) / np.maximum(_at(Rt, y) - _at(Lt, y), 1)
    x = _at(Lr, y) + s * (_at(Rr, y) - _at(Lr, y)) - 0.5
    return np.stack([x / (n - 1), st[:, 1]], -1)


# --- the fit grid (step 3): template lattice nodes laid on the photo, dragged by hand or by an agent ------------------
def _locate(pts: np.ndarray, tris: np.ndarray, q: np.ndarray):
    """For each query point: (triangle index, barycentric (k, 3)) of the triangle holding it - or, outside them all,
    of the one it is least outside (its affine extends past the edge)."""
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    v0, v1 = b - a, c - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    idx = np.empty(len(q), np.int64)
    bary = np.empty((len(q), 3))
    for i in range(0, len(q), 256):
        qq = q[i:i + 256]
        v2 = qq[:, None, :] - a[None]
        wb = (v2[..., 0] * v1[None, :, 1] - v1[None, :, 0] * v2[..., 1]) / den
        wc = (v0[None, :, 0] * v2[..., 1] - v2[..., 0] * v0[None, :, 1]) / den
        wa = 1 - wb - wc
        worst = np.minimum(np.minimum(wa, wb), wc)
        k = worst.argmax(1)
        r = np.arange(len(qq))
        idx[i:i + 256] = k
        bary[i:i + 256] = np.stack([wa[r, k], wb[r, k], wc[r, k]], 1)
    return idx, bary


def piece_to_photo(uv: np.ndarray, photo: np.ndarray, tris: np.ndarray, q: np.ndarray) -> np.ndarray:
    """(k, 2) photo px of the piece's uv points `q` through its mesh (uv -> photo per triangle; outside, the nearest
    triangle's affine carried on)."""
    k, bary = _locate(uv, tris, np.asarray(q, np.float64))
    return (bary[..., None] * photo[tris[k]]).sum(1)


def grid_tris(cols: int, rows: int) -> np.ndarray:
    t = []
    for j in range(rows):
        for i in range(cols):
            a = j * (cols + 1) + i
            t += [(a, a + 1, a + cols + 2), (a, a + cols + 2, a + cols + 1)]
    return np.asarray(t, np.int64)


_SPACING: ContextVar = ContextVar("grid_spacing", default=None)


@contextmanager
def grid_spacing(us=None, vs=None):
    """A saved grid's own column / row fractions (PrintGrid.us / vs: lines inserted or removed in the step 3 editor)
    for every grid_st inside - the checks and the render read the lattice through it."""
    tok = _SPACING.set((us, vs) if us is not None or vs is not None else None)
    try:
        yield
    finally:
        _SPACING.reset(tok)


def grid_st(cols: int, rows: int, us=None, vs=None) -> np.ndarray:
    """(n, 2) template fractions of the lattice nodes, row by row: even, or the column / row fractions `us` / `vs`
    (else the ones grid_spacing set, when their counts fit)."""
    if us is None and vs is None and _SPACING.get() is not None:
        us, vs = _SPACING.get()
    u = np.asarray(us, float) if us is not None and len(us) == cols + 1 else np.linspace(0, 1, cols + 1)
    v = np.asarray(vs, float) if vs is not None and len(vs) == rows + 1 else np.linspace(0, 1, rows + 1)
    s, t = np.meshgrid(u, v)
    return np.stack([s.ravel(), t.ravel()], 1)


BAND_PIECES = ("collar", "cuff", "hem")
BAND_ATTACH = {"collar": "bottom", "cuff": "top", "hem": "top"}  # the template band's side sewn to the garment
BAND_VISIBLE = {"cuff": 0.5}  # a cuff shows its front half, like its sleeve
BAND_GRID = (24, 4)  # a band's default lattice: along x across


def _corner(c: np.ndarray, i0: int, win: int, skip: int, k: int) -> int:
    """The contour index of the sharpest turn within `win` points of i0 on either side (past `skip` of it)."""
    n = len(c)
    best, bi = -2.0, i0
    for d in range(-win, win + 1):
        if abs(d) < skip:
            continue
        i = (i0 + d) % n
        a, b = c[(i - k) % n] - c[i], c[(i + k) % n] - c[i]
        cos = float(a @ b) / (np.hypot(*a) * np.hypot(*b) + 1e-9)  # 1: a sharp corner, -1: straight
        if cos > best:
            best, bi = cos, i
    return bi


def _resample(pl: np.ndarray, m: int) -> np.ndarray:
    seg = np.hypot(*np.diff(pl, axis=0).T)
    t = np.concatenate([[0], np.cumsum(seg)])
    u = np.linspace(0, t[-1], m)
    return np.stack([np.interp(u, t, pl[:, 0]), np.interp(u, t, pl[:, 1])], 1)


def _seam_edges(c: np.ndarray, m: np.ndarray, other: np.ndarray, area: float):
    """A short band (a cuff: hardly longer than thick, so its far ends say little) by its seam: the longest run of
    contour sewn to `other`, and the opposite run without the two short sides. (sewn, free) running the same way,
    or None when no run is long enough."""
    N = len(c)
    near = cv2.dilate((np.asarray(other) > 0).astype(np.uint8), np.ones((7, 7), np.uint8))
    ci = np.rint(c).astype(int)
    hit = near[np.clip(ci[:, 1], 0, m.shape[0] - 1), np.clip(ci[:, 0], 0, m.shape[1] - 1)] > 0
    if hit.all() or not hit.any():
        return None
    start = int(np.argmin(hit))  # begin the scan off the seam so no run wraps around
    best, cur, bs, cs = 0, 0, 0, 0
    for d in range(N):
        i = (start + d) % N
        if hit[i]:
            if cur == 0:
                cs = i
            cur += 1
            if cur > best:
                best, bs = cur, cs
        else:
            cur = 0
    if best < 8:
        return None
    sewn = c[np.arange(bs, bs + best) % N]
    seg = float(np.hypot(*np.diff(sewn, axis=0).T).sum())
    th = max(2.0, area / max(seg, 1.0))
    free = c[np.arange(bs + best, bs + N) % N]  # from the seam's end round to its start
    a, b = sewn[-1], sewn[0]
    keep = (np.hypot(*(free - a).T) >= 0.9 * th) & (np.hypot(*(free - b).T) >= 0.9 * th)
    idx = np.nonzero(keep)[0]
    if len(idx) < 4:
        return None
    free = free[idx[0]:idx[-1] + 1][::-1]  # the free side, turned to run the seam's way
    return sewn, free


def band_edges(mask: np.ndarray, other: np.ndarray | None, attach: str = "top", by_seam: bool = False):
    """A band piece (collar, cuff, hem: a strip, straight or curved) as its two long edges, each (k, 2) photo px
    running the same way (left to right), (top, bottom) in the template band's sense: `attach` is the template
    side sewn to the garment, matched to the edge that touches `other` (the rest of the garment). None if no strip."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    m = (lab == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0, :].astype(np.float64)
    if len(c) < 40:
        return None
    area, per = float(m.sum()), float(cv2.arcLength(c.astype(np.float32).reshape(-1, 1, 2), True))
    if by_seam and other is not None:
        e = _seam_edges(c, m, other, area)
        if e is not None:
            sewn, free = e
            span = sewn[-1] - sewn[0]
            if (span[0] < 0) if abs(span[0]) >= abs(span[1]) else (span[1] < 0):
                sewn, free = sewn[::-1], free[::-1]
            return (sewn, free) if attach == "top" else (free, sewn)
    th = max(2.0, 2 * area / per)  # the strip's thickness (area / half the perimeter)
    # the strip's two far ends: the farthest contour points (a diameter), then each end's second corner
    sub = c[:: max(1, len(c) // 400)]
    d = np.hypot(*(sub[:, None] - sub[None]).transpose(2, 0, 1))
    a, b = np.unravel_index(d.argmax(), d.shape)
    ia = int(np.argmin(np.hypot(*(c - sub[a]).T)))
    ib = int(np.argmin(np.hypot(*(c - sub[b]).T)))
    step = np.median(np.hypot(*np.diff(c, axis=0).T)) or 1.0
    win, k = int(2.0 * th / step) + 2, max(2, int(0.35 * th / step))
    ia2 = _corner(c, ia, win, max(2, int(0.4 * th / step)), k)
    ib2 = _corner(c, ib, win, max(2, int(0.4 * th / step)), k)
    N = len(c)

    def arc(i, j):  # contour points from i forward to j
        return c[np.arange(i, i + (j - i) % N + 1) % N]

    # the four corners in contour order: the arc between the two corners of an end is that end (short side)
    ends_a = sorted([ia, ia2], key=lambda i: (i - ib) % N)  # forward from b: the first met, then the second
    ends_b = sorted([ib, ib2], key=lambda i: (i - ia) % N)
    e1 = arc(ends_a[1], ends_b[0])          # from end a forward to end b
    e2 = arc(ends_b[1], ends_a[0])[::-1]    # the other side, turned to run from end a to end b too
    if len(e1) < 4 or len(e2) < 4:
        return None
    # left to right (or top to bottom for an upright strip)
    span = (e1[-1] + e2[-1]) / 2 - (e1[0] + e2[0]) / 2
    if (span[0] < 0) if abs(span[0]) >= abs(span[1]) else (span[1] < 0):
        e1, e2 = e1[::-1], e2[::-1]

    def touch(e):  # how much of the rest of the garment lies just outside this edge
        if other is None:
            return 0.0
        h, w = other.shape
        ring = np.zeros_like(m)
        cv2.polylines(ring, [np.rint(e).astype(np.int32).reshape(-1, 1, 2)], False, 1, max(2, int(th * 0.6)))
        return float((ring.astype(bool) & (np.asarray(other) > 0) & (m == 0)).sum())

    t1, t2 = touch(e1), touch(e2)
    sewn, free = (e1, e2) if t1 >= t2 else (e2, e1)
    if other is None or t1 == t2:  # unknown: the lower edge is the one sewn on (a collar: its outer arc)
        lower = e1 if np.mean(e1[:, 1]) > np.mean(e2[:, 1]) else e2
        sewn, free = (lower, e2 if lower is e1 else e1)
    return (sewn, free) if attach == "top" else (free, sewn)


def band_grid(mask: np.ndarray, other: np.ndarray | None, cols: int, rows: int, attach: str = "top",
              visible=1.0, by_seam: bool = False) -> np.ndarray | None:
    """A band's fit grid: (n, 2) photo px of each template lattice node - columns along the strip (end to end; with
    `visible` < 1 the middle of the template band on the strip, the rest carried on past its ends), rows across
    from the template's top edge to its bottom one. None when the piece is no strip."""
    e = band_edges(mask, other, attach, by_seam)
    if e is None:
        return None
    g = _band_lattice(e, cols, rows, visible)
    # the camera sees the cloth's outside: the print never shows mirrored. Edges laid "left to right" with the sewn
    # edge below the free one (a cuff on an arm raised behind the head, gen0016) turn the lattice over: run the
    # strip the other way
    if _lattice_turn(g, cols, rows) * _lattice_turn(grid_st(cols, rows), cols, rows) < 0:
        g = _band_lattice((e[0][::-1], e[1][::-1]), cols, rows, visible)
    return g


def _lattice_turn(P: np.ndarray, cols: int, rows: int) -> float:
    """The median signed area of a lattice's triangles (its turn, compared with the template's own)."""
    t = grid_tris(cols, rows)
    a, b, c = P[t[:, 0]], P[t[:, 1]], P[t[:, 2]]
    return float(np.median((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])))


def _band_lattice(e, cols: int, rows: int, visible) -> np.ndarray:
    m = 400
    top, bot = _resample(e[0], m), _resample(e[1], m)
    s = np.linspace(0, 1, cols + 1)
    vlo, vhi = span(visible)
    u = (s - vlo) / (vhi - vlo)  # template column -> strip fraction (past 0..1 outside the strip)
    mid = (top + bot) / 2
    L = float(np.hypot(*np.diff(mid, axis=0).T).sum())
    k = max(2, m // 4)  # a long base: an edge curling into a corner does not turn the extension back
    dirs = [(mid[0] - mid[k]), (mid[-1] - mid[-1 - k])]  # past the ends: straight on along the strip's middle,
    dirs = [v / max(np.hypot(*v), 1e-9) for v in dirs]   # every row the same way (the rows stay parallel)
    x = np.arange(m) / (m - 1)
    out = []
    for j in range(rows + 1):
        t = j / rows
        line = top * (1 - t) + bot * t
        pts = np.stack([np.interp(u, x, line[:, 0]), np.interp(u, x, line[:, 1])], 1)
        for side, sel in ((0, u < 0), (1, u > 1)):
            if sel.any():
                ex = (-u[sel] if side == 0 else u[sel] - 1) * L
                pts[sel] = (line[0] if side == 0 else line[-1]) + ex[:, None] * dirs[side]
        out.append(pts)
    return np.concatenate(out, 0)


def auto_grid(part: dict | None, box, mesh, piece: str, cols: int, rows: int, band=None, vis=None,
              labels=None, bend=None) -> np.ndarray:
    """The machine's fit as a grid: (n, 2) photo px of each template lattice node (the seam outline matched to
    the piece's outline, fit_map; a band - collar, cuff, hem - laid along its strip, `band` = (mask, rest of the
    garment) photo-sized; else its box over the piece's uv)."""
    b = _base(piece)
    if band is not None and b in BAND_PIECES:
        g = band_grid(band[0], band[1], cols, rows, BAND_ATTACH[b], BAND_VISIBLE.get(b, 1.0) if vis is None else vis,
                      b == "cuff")
        if g is not None:
            return g
    if piece in HARMONIC and part and part.get("polygon"):
        g = harmonic_grid(part["polygon"], box, mesh, piece, cols, rows, vis, labels, bend)
        if g is not None:
            return g
    uv, tris, photo = mesh.uvs(), mesh.tris(), mesh.verts()
    st = grid_st(cols, rows)
    q = fit_inverse((part or {}).get("polygon") or [], box, uv, tris, piece, st, vis=vis) if piece in FIT_PIECES \
        else st
    return piece_to_photo(uv, photo, tris, q)


def dart_box(polygon, box) -> dict | None:
    """A piece's V dart in its box's fractions ({apex, a, b, wh}: wh the box's size in canvas px, so the dart is
    sewn shut in px, as the render does), or None."""
    dt = dart_of(polygon) if polygon else None
    if dt is None:
        return None
    x, y, w, h = (float(v) for v in box)
    return {**{k: (np.asarray(dt[k], np.float64) - (x, y)) / (w, h) for k in ("apex", "a", "b")},
            "sides": [[((np.asarray(p, np.float64) - (x, y)) / (w, h)).tolist() for p in s] for s in dt["sides"]],
            "wh": (w, h)}


def lattice_open(st: np.ndarray, dart: dict | None, inverse: bool = True) -> np.ndarray:
    """A grid's lattice fractions -> the template's own box fractions (inverse=False: back). A piece with a sewn
    dart (the cap's crown) has its lattice laid evenly on the template with the dart shut, so no node sits in the
    notch - nodes there all fell onto the centre seam and the cells round the apex drew a smear of the seam (a grey
    wedge in step 3's editor). Without a dart: the same fractions."""
    st = np.asarray(st, np.float64)
    if not dart:
        return st
    wh = np.asarray(dart.get("wh") or (1.0, 1.0), np.float64)
    d = {k: np.asarray(dart[k], np.float64) * wh for k in ("apex", "a", "b")}
    return dart_close(st.reshape(-1, 2) * wh, d, inverse=inverse).reshape(st.shape) / wh


def tri_map(points, st, tris, mesh, grid: int = 48, dart: dict | None = None) -> np.ndarray:
    """grid_map for a triangle-mode grid (PrintGrid.st / tris): each photo point of the piece's uv lattice -> the
    triangle holding it -> its template fraction."""
    uv, mt, photo = mesh.uvs(), mesh.tris(), mesh.verts()
    g = np.linspace(0, 1, grid)
    q = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    px = piece_to_photo(uv, photo, mt, q)
    T = np.asarray(tris, np.int64)
    k, bary = _locate(np.asarray(points, np.float64), T, px)
    out = (bary[..., None] * np.asarray(st, np.float64)[T[k]]).sum(1)
    return lattice_open(out, dart).reshape(grid, grid, 2)


def tri_lattice(points, st, tris, cols: int, rows: int) -> np.ndarray:
    """A triangle-mode grid sampled at an even cols x rows lattice: ((cols + 1) * (rows + 1), 2) photo px, row by
    row - what the lattice checks and tools read."""
    s, t = np.meshgrid(np.linspace(0, 1, cols + 1), np.linspace(0, 1, rows + 1))
    q = np.stack([s.ravel(), t.ravel()], 1)
    T = np.asarray(tris, np.int64)
    k, bary = _locate(np.asarray(st, np.float64), T, q)
    return (bary[..., None] * np.asarray(points, np.float64)[T[k]]).sum(1)


def grid_map(points: np.ndarray, cols: int, rows: int, mesh, grid: int = 48, dart: dict | None = None) -> np.ndarray:
    """A fit grid as a design map: (grid, grid, 2) template fractions (of the piece's box) of each point of the
    piece's uv lattice - uv -> photo (mesh) -> where the dragged grid lays the template there. `dart` (dart_box):
    the lattice is on the template sewn shut (lattice_open)."""
    uv, tris, photo = mesh.uvs(), mesh.tris(), mesh.verts()
    g = np.linspace(0, 1, grid)
    q = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    px = piece_to_photo(uv, photo, tris, q)
    gt = grid_tris(cols, rows)
    k, bary = _locate(np.asarray(points, np.float64), gt, px)
    st = (bary[..., None] * grid_st(cols, rows)[gt[k]]).sum(1)
    return lattice_open(st, dart).reshape(grid, grid, 2)


# --- the harmonic fit: the piece's mesh laid onto the template's visible outline, folding nowhere -----------------
HARMONIC = ("L", "R", "F", "B", "pocket") + CAP_PIECES  # sleeves: a bent arm folded the row-by-row fit at the elbow


def _boundary_loop(tris: np.ndarray) -> np.ndarray:
    """The mesh's outer boundary as an ordered loop of vertex indices (the longest loop). Walks the boundary's
    directed edges (as the triangles run), so a pinch vertex (two boundary loops touching) is passed through, not
    a dead end that cuts the loop short."""
    from collections import defaultdict
    cnt = defaultdict(int)
    for a, b, c in tris:
        for e in ((a, b), (b, c), (c, a)):
            cnt[tuple(sorted(e))] += 1
    out = defaultdict(list)
    for a, b, c in tris:
        for u, v in ((a, b), (b, c), (c, a)):
            if cnt[tuple(sorted((u, v)))] == 1:
                out[int(u)].append(int(v))
    best: list = []
    for start in list(out):
        if not out[start]:
            continue
        loop, cur = [start], start
        while out[cur]:
            cur = out[cur].pop()
            if cur == start and not out[start]:
                break
            loop.append(cur)
        if loop[-1] == start:
            loop.pop()
        if len(loop) > len(best):
            best = loop
    return np.asarray(best, np.int64)


def visible_outline(polygon, box, vis, n: int = 256) -> np.ndarray | None:
    """The template piece's visible part (`vis` of each row) as a closed outline, canvas px (k, 2)."""
    bx, by, bw, bh = box
    tmpl = np.zeros((n, n), np.uint8)
    poly = (np.asarray(polygon, np.float64) - (bx, by)) / (bw, bh) * (n - 1)
    cv2.fillPoly(tmpl, [np.rint(poly * 4).astype(np.int32)], 1, shift=2)
    pt = _profiles(tmpl > 0)
    if pt is None:
        return None
    (Lt, Rt), _ = pt
    a, z = span(vis)
    rows = np.flatnonzero(tmpl.any(1))
    r0, r1 = rows[0], rows[-1] + 1
    ys = np.linspace(r0, r1, 120)
    L = np.interp(ys, np.arange(n), Lt)
    R = np.interp(ys, np.arange(n), Rt)
    L, R = L + (R - L) * a, L + (R - L) * z
    out = np.r_[np.c_[L, ys], np.c_[R, ys][::-1]]
    return np.c_[bx + out[:, 0] / (n - 1) * bw, by + out[:, 1] / (n - 1) * bh]


def _project(poly: np.ndarray, pts: np.ndarray):
    """Nearest point on a closed polyline for each point: (points, arc position 0..1, distance)."""
    a, b = poly, np.roll(poly, -1, 0)
    seg = b - a
    ln = np.hypot(*seg.T)
    cum = np.r_[0, np.cumsum(ln)]
    tot = cum[-1]
    d2 = []
    best = np.full(len(pts), np.inf)
    out = np.zeros_like(pts)
    pos = np.zeros(len(pts))
    for i in range(len(a)):
        t = np.clip(((pts - a[i]) @ seg[i]) / max(ln[i] ** 2, 1e-12), 0, 1)
        q = a[i] + t[:, None] * seg[i]
        dd = np.hypot(*(pts - q).T)
        sel = dd < best
        best[sel], out[sel], pos[sel] = dd[sel], q[sel], (cum[i] + t[sel] * ln[i]) / tot
    del d2
    return out, pos, best, poly, cum / tot


def _arc(pts: np.ndarray) -> np.ndarray:
    """Cumulative length along an open polyline, 0..1."""
    c = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    return c / max(c[-1], 1e-9)


def _along(pts: np.ndarray, t: np.ndarray) -> np.ndarray:
    a = _arc(pts)
    return np.c_[np.interp(t, a, pts[:, 0]), np.interp(t, a, pts[:, 1])]


def _runs(flag: np.ndarray) -> list[tuple[int, int]]:
    """Runs of True in a cyclic flag array: [(start, length)]."""
    n = len(flag)
    if flag.all():
        return [(0, n)]
    if not flag.any():
        return []
    s0 = int(np.flatnonzero(~flag)[0])
    out, i = [], 0
    while i < n:
        j = (s0 + i) % n
        if flag[j]:
            k = i
            while k < n and flag[(s0 + k) % n]:
                k += 1
            out.append((j, k - i))
            i = k
        else:
            i += 1
    return out


def sleeve_outline_parts(polygon, box, vis, n: int = 256):
    """The template sleeve's visible part as its four sides, canvas px: (armhole, side A, cuff edge, side B), each
    an (k, 2) polyline; armhole runs from side A's top to side B's top, the cuff edge from side A's bottom to side
    B's bottom. The armhole is the top row plus, on a side at the sleeve's own edge (span 0 or 1), the cap above
    the widest row; a side inside the sleeve (the centre line) is never armhole."""
    bx, by, bw, bh = box
    tmpl = np.zeros((n, n), np.uint8)
    poly = (np.asarray(polygon, np.float64) - (bx, by)) / (bw, bh) * (n - 1)
    cv2.fillPoly(tmpl, [np.rint(poly * 4).astype(np.int32)], 1, shift=2)
    rows = np.flatnonzero(tmpl.sum(1) >= 2)
    if len(rows) < 8:
        return None
    # a horizontal bottom edge rasterised: its last row can be a stub of it (part of the line) - not the cuff's width
    wr = tmpl[rows].sum(1)
    while len(rows) > 8 and wr[-1] < 0.9 * wr[-4]:
        rows, wr = rows[:-1], wr[:-1]
    # the outline's own rows (as checks.target_st measures it), not a fitted curve
    Lr = np.array([np.flatnonzero(tmpl[r])[0] for r in rows], np.float64)
    Rr = np.array([np.flatnonzero(tmpl[r])[-1] for r in rows], np.float64)
    a, z = span(vis)
    r0, r1 = float(rows[0]), float(rows[-1])
    ys = np.linspace(r0, r1, 200)
    Lf, Rf = np.interp(ys, rows, Lr), np.interp(ys, rows, Rr)
    wid = Rf - Lf
    cap = int(np.argmax(wid >= 0.97 * wid.max()))  # the cap's low point: the sleeve as wide as it gets
    cap = max(cap, 1)
    xa, xz = Lf + wid * a, Lf + wid * z
    to_c = lambda x, y: np.c_[bx + x / (n - 1) * bw, by + y / (n - 1) * bh]  # noqa: E731
    sideA, sideB = to_c(xa, ys), to_c(xz, ys)
    ia = cap if a <= 0.02 else 0  # where side A leaves the armhole
    ib = cap if z >= 0.98 else 0
    arm = np.r_[sideA[:ia + 1][::-1], sideB[:ib + 1]]
    return arm, sideA[ia:], np.r_[sideA[-1:], sideB[-1:]], sideB[ib:]


def _photo_parts(loop_xy: np.ndarray, labels: np.ndarray, own: int, arm_labels, cuff_labels, r: int = 6):
    """The piece's boundary loop (photo px) split by what lies just outside it: (armhole run, cuff run) as
    (start, length) in the loop, or None. A vertex lies on the armhole where the body (arm_labels) is next to it,
    on the cuff where a cuff is."""
    h, w = labels.shape
    n = len(loop_xy)
    near_arm, near_cuff = np.zeros(n, bool), np.zeros(n, bool)
    for i, (x, y) in enumerate(loop_xy):
        x0, x1 = int(max(0, x - r)), int(min(w, x + r + 1))
        y0, y1 = int(max(0, y - r)), int(min(h, y + r + 1))
        win = labels[y0:y1, x0:x1]
        win = win[(win != own)]
        if win.size:
            near_arm[i] = np.isin(win, arm_labels).mean() > 0.3
            near_cuff[i] = np.isin(win, cuff_labels).mean() > 0.3
    # small gaps closed, one longest run each
    def best(flag):
        k = 2
        f = flag.copy()
        for _ in range(k):
            f = f | (np.roll(f, 1) & np.roll(f, -1))
        rs = _runs(f)
        return max(rs, key=lambda r: r[1]) if rs and max(r[1] for r in rs) >= 3 else None
    return best(near_arm), best(near_cuff & ~near_arm)


CUFF_FOREIGN = 254  # a label no piece has: the other sleeve's cuff, as _photo_parts sees it


def _own_cuffs(labels: np.ndarray, own: int, other: int, cuff: int) -> np.ndarray:
    """The panel map with every cuff that is sewn to the other sleeve (it touches that sleeve more, like
    layers.split_cuffs) relabelled CUFF_FOREIGN: arms folded across the body lay one sleeve's cuff over the other
    sleeve, and that edge is no cuff seam of this one (gen0014: L's cuff run on R's cuff, L 100 -> 63 when the cuff
    moved 8 px)."""
    m = labels == cuff
    if not m.any() or not (labels == own).any():
        return labels
    n, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    out = None
    k = np.ones((7, 7), np.uint8)
    for i in range(1, n):
        part = (cc == i).astype(np.uint8)
        ring = cv2.dilate(part, k).astype(bool)
        mine, theirs = int((ring & (labels == own)).sum()), int((ring & (labels == other)).sum())
        if theirs > mine:
            if out is None:
                out = labels.copy()
            out[part.astype(bool)] = CUFF_FOREIGN
    return labels if out is None else out


ARM_FRAC = 0.25  # how much of the body-side run below the shoulder tip is the armhole seam (the rest: the arm
# lying against the body)


def _trim_armhole(loop_xy: np.ndarray, arm: tuple[int, int], frac: float) -> tuple[int, int]:
    """The armhole seam out of the run of boundary next to the body: from the shoulder tip (the run's higher end) up
    to the first sharp turn (an arm bent across the body runs on along the forearm), then `frac` of that by length."""
    n = len(loop_xy)
    s0, k = arm
    ids = (s0 + np.arange(k)) % n
    if loop_xy[ids[-1], 1] < loop_xy[ids[0], 1]:
        ids = ids[::-1]
    pts = loop_xy[ids]
    if len(pts) >= 7:
        d = 3
        v1 = pts[d:-d] - pts[:-2 * d]
        v2 = pts[2 * d:] - pts[d:-d]
        ang = np.degrees(np.abs(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1))))
        sharp = np.flatnonzero(ang > 50)
        if len(sharp):
            ids, pts = ids[:sharp[0] + d + 1], pts[:sharp[0] + d + 1]
    a = _arc(pts)
    m = max(2, int(np.searchsorted(a, frac)) + 1)
    ids = ids[:m]
    # back to (start, length) in loop order
    if len(ids) > 1 and (ids[1] - ids[0]) % n != 1:
        ids = ids[::-1]
    return int(ids[0]), len(ids)


def _arm_frac(loop_xy: np.ndarray, arm, cuff, parts_t) -> float:
    """How much of the run along the body is the armhole seam: the armhole and the cuff seam both go round the arm,
    so the photo armhole ~ the template's armhole x (the photo cuff seam / the template's). The rest of the run is
    the arm lying against the body (a long sleeve hanging); a tee's whole run is armhole. ARM_FRAC when unsure."""
    n = len(loop_xy)
    seg = lambda r: float(np.hypot(*np.diff(loop_xy[(r[0] + np.arange(r[1])) % n], axis=0).T).sum())  # noqa: E731
    tl = lambda q: float(np.hypot(*np.diff(q, axis=0).T).sum())  # noqa: E731
    tarm, _tA, tcuff, _tB = parts_t
    run, open_px, t_open = seg(arm), seg(cuff), tl(tcuff)
    if run < 1 or open_px < 1 or t_open < 1:
        return ARM_FRAC
    return float(np.clip(tl(tarm) * open_px / t_open / run, 0.15, 1.0))


def _opening(loop_xy: np.ndarray, arm: tuple[int, int]) -> tuple[int, int] | None:
    """A sleeve's opening (no cuff piece): of the runs between two corners - the sharp corners in the boundary's
    half far from the armhole (the shoulder tip's corner left out) and the armhole's lower end (the armpit: often the
    opening's inner corner) - the one lying farthest from the armhole on average, not holding it. (start, length) in
    the loop, or None. (The two sharpest corners, or the run farthest from the armhole without corners, were tried:
    they took the outer side or the underarm bit for the opening on 9129 / dfe2.)"""
    n = len(loop_xy)
    if n < 16:
        return None
    ia = (arm[0] + np.arange(arm[1])) % n
    d = max(2, n // 40)
    v1 = loop_xy - np.roll(loop_xy, d, 0)
    v2 = np.roll(loop_xy, -d, 0) - loop_xy
    turn = np.degrees(np.abs(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1))))
    far = np.hypot(*(loop_xy - loop_xy[ia].mean(0)).T)
    ok = far > np.median(far)
    ok[ia] = False
    m = max(2, n // 16)
    low_last = loop_xy[ia[-1], 1] >= loop_xy[ia[0], 1]
    tip, pit = (int(ia[0]), int(ia[-1])) if low_last else (int(ia[-1]), int(ia[0]))
    ok[(tip + np.arange(-m, m + 1)) % n] = False  # the shoulder tip's corner
    cand = np.flatnonzero(ok & (turn >= 30))
    corners = [int(c) for c in cand[np.argsort(-turn[cand])]]
    # non-max suppression: one vertex per corner
    kept: list[int] = []
    for c in corners:
        if all(min((c - k) % n, (k - c) % n) >= max(3, n // 12) for k in kept):
            kept.append(c)
    kept = kept[:4] + [pit]
    inner = set(ia.tolist()) - {pit}
    best, score = None, -1.0
    for a in kept:
        for b in kept:
            if a == b:
                continue
            run = (a + np.arange((b - a) % n + 1)) % n
            if len(run) < 3 or inner & set(run.tolist()):
                continue
            sc = float(far[run].mean())
            if sc > score:
                best, score = (a, len(run)), sc
    return best


def _segment_targets(loop_xy, T0_loop, parts_t, arm, cuff, vis=None):
    """Each boundary vertex's template point by sides: armhole run -> template armhole, cuff run -> cuff edge,
    the two runs between -> the two sides (by arc length). The direction of each side is chosen so the armhole's
    end nearer the photo's top matches the template armhole's end nearer its top."""
    n = len(loop_xy)
    tarm, tA, tcuff, tB = parts_t
    idx = lambda s, k: (s + np.arange(k)) % n  # noqa: E731
    ia, ic = idx(*arm), idx(*cuff)
    # the loop from the armhole's end to the cuff's start and from the cuff's end to the armhole's start
    a_end, c_start = ia[-1], ic[0]
    c_end, a_start = ic[-1], ia[0]
    g1 = idx(a_end, (c_start - a_end) % n + 1)
    g2 = idx(c_end, (a_start - c_end) % n + 1)
    # which template side goes with g1: the armhole run goes a_start -> a_end; the template armhole goes A-top ->
    # B-top. Match by the row-fit start positions (T0): the end of the photo armhole whose T0 lies nearer side B's
    # top is B's.
    # the shoulder tip (the armhole's higher end in the photo) is the sleeve's centre line: the template side
    # nearer the middle of the flat sleeve; with no clear answer the row fit decides
    lo, hi = span(vis)
    if abs(abs(lo - 0.5) - abs(hi - 0.5)) > 0.05 and abs(loop_xy[ia[0], 1] - loop_xy[ia[-1], 1]) > 5:
        end_is_tip = loop_xy[ia[-1], 1] < loop_xy[ia[0], 1]
        a_is_centre = abs(lo - 0.5) < abs(hi - 0.5)
        a_end_is_A = end_is_tip == a_is_centre
    else:
        dA = np.hypot(*(T0_loop[ia[-1]] - tA[0])) + np.hypot(*(T0_loop[ia[0]] - tB[0]))
        dB = np.hypot(*(T0_loop[ia[-1]] - tB[0])) + np.hypot(*(T0_loop[ia[0]] - tA[0]))
        a_end_is_A = dA < dB

    def lay(a_is_A: bool) -> np.ndarray:
        if a_is_A:  # a_end ~ A's top: the armhole runs B -> A along the loop
            arm_t, s1, s2, cuff_t = tarm[::-1], tA, tB[::-1], tcuff
        else:
            arm_t, s1, s2, cuff_t = tarm, tB, tA[::-1], tcuff[::-1]
        o = np.zeros((n, 2))
        for ids, tgt in ((ia, arm_t), (ic, cuff_t), (g1, s1), (g2, s2)):
            o[ids] = _along(tgt, _arc(loop_xy[ids]))
        return o
    out = lay(a_end_is_A)
    # the camera sees the cloth's outside: the print never shows mirrored, so the loop keeps its turn on the
    # template. An arm folded across the body (its higher armhole end is not the shoulder tip) can pick the sides
    # the wrong way round: then the other pairing.
    if _turn(out) * _turn(loop_xy) < 0:
        out = lay(not a_end_is_A)
    return out


def _turn(p: np.ndarray) -> float:
    """A closed polyline's signed area (its turn: + / - for the two directions round it)."""
    return float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


# --- the body (F / B): the same harmonic fit, its outline cut at landmarks (neck, shoulders, armpits, hem corners) ---
BODY_MONOTONE = True  # free the stretches of a run that turn back along its chord (see body_harmonic_fit)
BODY_BACK = 0.004  # ... by more than this (of the piece's size): a pixel step is no turn
BODY_FREE = 0.06  # a side / shoulder / hem vertex this far (of the piece's size) off its run's chord is covered
# (a forearm across the body, hair over a shoulder, a hand at the hem): left free


def _template_loop(polygon, box, n: int = 512):
    """The template piece's outline inside its box (a body's band cut off), canvas px (k, 2), as a raster contour."""
    bx, by, bw, bh = box
    m = np.zeros((n, n), np.uint8)
    poly = (np.asarray(polygon, np.float64) - (bx, by)) / (bw, bh) * (n - 1)
    cv2.fillPoly(m, [np.rint(poly * 4).astype(np.int32)], 1, shift=2)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    c = c[:: max(1, len(c) // 600)]
    return np.c_[bx + c[:, 0] / (n - 1) * bw, by + c[:, 1] / (n - 1) * bh]


def _far_from_chord(pts: np.ndarray, i: int, j: int) -> int:
    """Index (in pts) of the point between i and j (forward, cyclic) farthest from the chord i-j."""
    n = len(pts)
    ids = (i + np.arange((j - i) % n + 1)) % n
    a, b = pts[i], pts[j]
    d = b - a
    ln = max(float(np.hypot(*d)), 1e-9)
    dist = np.abs((pts[ids, 0] - a[0]) * d[1] - (pts[ids, 1] - a[1]) * d[0]) / ln
    return int(ids[int(np.argmax(dist))])


def _body_landmarks_template(loop: np.ndarray) -> dict | None:
    """neckL/neckR (the neckline's ends: the top points either side), shoulderL/R (the shoulder's outer end: the
    point farthest from the chord neck side - armpit), armpitL/R (the topmost point at the side's widest), botL/R
    (the bottom corners) as indices into the template loop. L = the canvas' left."""
    x, y = loop[:, 0], loop[:, 1]
    cx = (x.min() + x.max()) / 2
    h = y.max() - y.min()
    w = x.max() - x.min()
    top = y <= y.min() + 0.02 * h
    left, right = np.flatnonzero(top & (x < cx)), np.flatnonzero(top & (x >= cx))
    if not len(left) or not len(right):
        return None
    neckL, neckR = int(left[np.argmax(x[left])]), int(right[np.argmin(x[right])])
    bot = y >= y.max() - 0.01 * h
    bl, br = np.flatnonzero(bot & (x < cx)), np.flatnonzero(bot & (x >= cx))
    if not len(bl) or not len(br):
        return None
    botL, botR = int(bl[np.argmin(x[bl])]), int(br[np.argmax(x[br])])
    n = len(loop)

    def side(neck, botc, sign):
        """Walking from the neck's end down to the bottom corner (the short way, not over the neckline): the
        shoulder tip = where the edge first stops going out; the armpit = where it is back at the side's line
        after the armhole's curve in."""
        fwd, back = _span(n, neck, botc), _span(n, botc, neck)[::-1]
        path = fwd if len(fwd) <= len(back) else back
        u = sign * (cx - x[path])  # how far out (to this side)
        k = len(path)
        if k < 8:
            return None
        # the shoulder tip: the first local max of u (going out, then the armhole turns in)
        tip = None
        for i in range(1, k - 1):
            if u[i] >= u[:i + 1].max() - 1e-9 and (u[i:min(k, i + max(3, k // 8))] < u[i] - 0.015 * w).any():
                tip = i
                break
        if tip is None:
            return None
        side_u = float(np.median(u[int(0.7 * k):]))  # the side's line, low down
        after = np.flatnonzero((np.arange(k) > tip) & (u >= side_u - 0.01 * w))
        if not len(after):
            return None
        # past the armhole's inward curve: the first point back at the side after u dipped
        dip = tip + int(np.argmin(u[tip:after[-1] + 1]))
        back_at = after[after >= dip]
        ap = int(back_at[0]) if len(back_at) else int(after[0])
        return int(path[tip]), int(path[ap])

    l, r = side(neckL, botL, 1.0), side(neckR, botR, -1.0)
    if l is None or r is None:
        return None
    (sL, armpitL), (sR, armpitR) = l, r
    return {"neckL": neckL, "neckR": neckR, "shoulderL": sL, "shoulderR": sR, "armpitL": armpitL,
            "armpitR": armpitR, "botL": botL, "botR": botR}


def _arclen(pts: np.ndarray) -> float:
    return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0


def _span(n: int, i: int, j: int) -> np.ndarray:
    return (i + np.arange((j - i) % n + 1)) % n


def _body_landmarks_photo(xy: np.ndarray, labels, own: int, tl: np.ndarray, lt: dict, r: int = 6) -> dict | None:
    """The same landmarks on the photo piece's boundary loop (xy, photo px), from what lies next to it: the collar /
    hood (the neckline), each sleeve (the armhole, from its highest end - the shoulder tip - as long as the
    template's armhole scaled by neck / template neck), the hem (the bottom; without one, the lowest corners)."""
    from fullprint.layers import NAMES
    n = len(xy)
    h, w = labels.shape

    def around(rad):
        out = []
        for x, y in xy:
            x0, x1 = int(max(0, x - rad)), int(min(w, x + rad + 1))
            y0, y1 = int(max(0, y - rad)), int(min(h, y + rad + 1))
            win = labels[y0:y1, x0:x1]
            win = win[win != own]
            vals, cnt = np.unique(win, return_counts=True) if win.size else (np.array([0]), np.array([1]))
            out.append(dict(zip(vals.tolist(), (cnt / cnt.sum()).tolist())))
        return out
    near, wide = around(r), None

    def runs_of(codes):
        nonlocal wide
        for k, nb in enumerate((near, None)):
            if nb is None:  # nothing within r: a gap left open between the pieces (a wall seen through) - look wider
                wide = wide or around(3 * r)
                nb = wide
            flag = np.array([sum(d.get(c, 0) for c in codes) > (0.3 if k == 0 else 0.15) for d in nb])
            f = flag.copy()
            for _ in range(2):
                f = f | (np.roll(f, 1) & np.roll(f, -1))
            rs = [q for q in _runs(f) if q[1] >= 3]
            if rs:
                return rs
        return []
    code = lambda k: NAMES.index(k) + 1  # noqa: E731
    neck = runs_of([code("collar"), code("hood")])
    if not neck:
        return None
    s0, k = max(neck, key=lambda r: r[1])
    s_neck, k_neck = s0, k
    ends = [s0, (s0 + k - 1) % n]
    neckL, neckR = sorted(ends, key=lambda i: xy[i, 0])
    # the template neckline: the short way between its ends that dips (the longer of the two is the rest)
    m = len(tl)
    a1, a2 = _span(m, lt["neckL"], lt["neckR"]), _span(m, lt["neckR"], lt["neckL"])
    t_neck = min(_arclen(tl[a1]), _arclen(tl[a2]))
    scale = _arclen(xy[_span(n, s0, (s0 + k - 1) % n)]) / max(t_neck, 1e-9)
    out = {"neckL": neckL, "neckR": neckR}
    # armholes: the sleeve-side run whose top is highest. The front piece laid outside up has the wearer's right
    # sleeve R on the canvas' left; the back piece laid outside up the wearer's left sleeve L (gen0012, a back view:
    # paired as the front, B's shoulders were pinned ~40 px off)
    back = NAMES[own - 1] == "B"
    pairs = (("L", "L"), ("R", "R")) if back else (("L", "R"), ("R", "L"))
    found = {side: runs_of([code(sl)]) for side, sl in pairs}
    hidden = [side for side, rs in found.items() if not rs]
    if len(hidden) == 2 or (hidden and not HIDDEN_ARMHOLE_MIRROR):
        return None
    for side, sl in pairs:
        rs = found[side]
        if not rs:
            continue
        s0, k = min(rs, key=lambda r: xy[_span(n, r[0], (r[0] + r[1] - 1) % n), 1].min())
        ids = _span(n, s0, (s0 + k - 1) % n)
        if xy[ids[-1], 1] < xy[ids[0], 1]:
            ids = ids[::-1]
        tip = int(ids[0])
        sh, ap = lt["shoulder" + side], lt["armpit" + side]
        t_arm = min(_arclen(tl[_span(m, sh, ap)]), _arclen(tl[_span(m, ap, sh)]))
        a = np.r_[0, np.cumsum(np.hypot(*np.diff(xy[ids], axis=0).T))]
        out["shoulder" + side] = tip
        # the armpit: where the sleeve run ends - unless the run goes on far past the template's armhole length (an
        # arm lying across the body runs along the side too), then at that length. The neck-scaled length alone
        # put dfe2's armpits ~80 px high (a front-view neck reads shorter than the template's): F 58
        want = t_arm * scale
        out["armpit" + side] = int(ids[-1] if a[-1] <= ARMHOLE_RUN_MAX * want
                                   else ids[min(len(ids) - 1, int(np.searchsorted(a, want)))])
    hid_free = np.zeros(n, bool)
    if hidden:
        # one armhole hidden all the way (long hair over a shoulder, gen0028): no sleeve touches the body on that
        # side, so the whole fit fell back to the old row fit (template neckline ~150 px off). Its shoulder tip and
        # armpit: the boundary points nearest the seen side's mirrored about the neck's middle; the stretch between
        # its neck end and its armpit is the hair's edge, no seam - left free (placed by the smooth map)
        side = hidden[0]
        seen = "R" if side == "L" else "L"
        cx = (xy[neckL, 0] + xy[neckR, 0]) / 2
        far = (xy[:, 0] - cx) * (cx - xy[out["shoulder" + seen], 0]) > 0
        if far.sum() < 3:
            return None
        for k in ("shoulder", "armpit"):
            p = np.array([2 * cx - xy[out[k + seen], 0], xy[out[k + seen], 1]])
            d = np.where(far, np.hypot(*(xy - p).T), np.inf)
            out[k + side] = int(np.argmin(d))
        nend = min((neckL, neckR), key=lambda i: abs(xy[i, 0] - xy[out["shoulder" + side], 0]))
        sp = min((_span(n, nend, out["armpit" + side]), _span(n, out["armpit" + side], nend)), key=len)
        hid_free[sp] = True
        hid_free[[nend]] = False
    hem = runs_of([code("hem")])
    width = float(xy[:, 0].max() - xy[:, 0].min())
    hem = [q for q in hem if _arclen(xy[_span(n, q[0], (q[0] + q[1] - 1) % n)]) > 0.5 * width]  # a pocket over it
    out["_hem"] = bool(hem)
    if hem:
        s0, k = max(hem, key=lambda r: r[1])
        ends = [s0, (s0 + k - 1) % n]
        out["botL"], out["botR"] = sorted(ends, key=lambda i: xy[i, 0])
    else:
        cx = (xy[:, 0].min() + xy[:, 0].max()) / 2
        lo = xy[:, 1] > np.median(xy[:, 1])
        out["botL"] = int(np.argmax(np.where(lo & (xy[:, 0] < cx), xy[:, 1] + 0.5 * (cx - xy[:, 0]), -1e9)))
        out["botR"] = int(np.argmax(np.where(lo & (xy[:, 0] >= cx), xy[:, 1] + 0.5 * (xy[:, 0] - cx), -1e9)))
    # which neck end is which: the one nearer each shoulder tip
    if np.hypot(*(xy[out["neckL"]] - xy[out["shoulderL"]])) > np.hypot(*(xy[out["neckR"]] - xy[out["shoulderL"]])):
        out["neckL"], out["neckR"] = out["neckR"], out["neckL"]
    if ARMPIT_LOW:
        # an arm hanging close along the side touches the body down to the hem: the sleeve run then ends by the hem
        # corner, and when the neck scale reads long (a hood's V) the length cut never fires - the armpit sat 50 px
        # over the hem corner and the template's whole side below the armpit fanned into it (gen0059 B, rows r20-r35).
        # An armpit that low: placed along the side by the template's shoulder-armpit / shoulder-hem share
        top = min(xy[out["neckL"], 1], xy[out["neckR"], 1])
        for side in ("L", "R"):
            if side in hidden:
                continue
            tip, ap, bt = out["shoulder" + side], out["armpit" + side], out["bot" + side]
            if xy[ap, 1] - top <= ARMPIT_LOW * (xy[bt, 1] - top):
                continue
            sp = min((_span(n, tip, bt), _span(n, bt, tip)[::-1]),
                     key=lambda q: (out["neckL"] in q) + (out["neckR"] in q) + 1e-6 * len(q))
            sh, tap, tb = lt["shoulder" + side], lt["armpit" + side], lt["bot" + side]
            t_a = min(_arclen(tl[_span(m, sh, tap)]), _arclen(tl[_span(m, tap, sh)]))
            t_s = t_a + min(_arclen(tl[_span(m, tap, tb)]), _arclen(tl[_span(m, tb, tap)]))
            a = np.r_[0, np.cumsum(np.hypot(*np.diff(xy[sp], axis=0).T))]
            j = int(np.searchsorted(a, a[-1] * t_a / max(t_s, 1e-9)))
            out["armpit" + side] = int(sp[min(max(j, 1), len(sp) - 2)])
    # covered by a piece in front (a pocket): those boundary vertices stay free
    front = [code(k) for k in ("pocket",)]
    out["_covered"] = np.array([sum(d.get(c, 0) for c in front) > 0.3 for d in near]) | hid_free
    # an arm / hand across the body (sleeve, cuff next to the edge): covered too, below the armholes
    arm = [code(k) for k in ("L", "R", "cuff")]
    out["_armnear"] = np.array([sum(d.get(c, 0) for c in arm) > 0.3 for d in near])
    # the photo's frame cuts the piece (a tee's hem below the picture): that edge is no seam
    out["_framed"] = (xy[:, 0] <= 2) | (xy[:, 1] <= 2) | (xy[:, 0] >= w - 3) | (xy[:, 1] >= h - 3)
    out["_scale"] = scale
    # the body's width between the armpits against the template's: how long the template's side reads on the photo
    # where the frame cuts it. A front view's neckline (a 3D curve) reads longer than the template's, so the neck
    # scale stretched dfe2's rows below the armpits ~25% taller than wide
    tw = float(np.hypot(*(tl[lt["armpitL"]] - tl[lt["armpitR"]])))
    pw = float(np.hypot(*(xy[out["armpitL"]] - xy[out["armpitR"]])))
    out["_wscale"] = pw / tw if tw > 1e-6 else None
    # the neck run along a hood: the hood lies over the body there, the neckline (where the hood is sewn on) sits
    # inside it, out of sight - the run is the hood's edge, no seam (the person, 2026-12-08: pinned as the neckline,
    # the rows under the neck were drawn long up to the hood's edge)
    nids = _span(n, s_neck, (s_neck + k_neck - 1) % n)
    hc, cc = code("hood"), code("collar")
    out["_hoodneck"] = bool(sum(near[i].get(hc, 0) for i in nids) > sum(near[i].get(cc, 0) for i in nids))
    out["_hoodnear"] = np.array([d.get(hc, 0) > 0.3 for d in near])
    return out


ARMPIT_LOW = 0.7  # an armpit lower than this share of neck-to-hem: placed by the template's side share instead
ARMHOLE_RUN_MAX = 1.4  # a sleeve run up to this x the neck-scaled armhole length ends at the armpit
HOOD_BACK_FREE = True  # a back's edge along a hood lying over it: free (covered), not pinned as the neckline
HIDDEN_ARMHOLE_MIRROR = True  # one armhole hidden whole (hair): its landmarks mirrored from the seen side, left free
FRAMED_BY_WIDTH = True  # a side the frame cuts: its seen share of the template's side by the armpit-to-armpit scale
FRAMED_PARTIAL = True  # a side the frame cuts lays only its seen share of the template's side (lost in a refactor)
RUN_SHARE_WHOLE = True  # a run's kept points by where they lie along the whole run (a covered end still counts)
FRAMED_SEEN_MAX = 0.95  # ...at most this share: the hem is out of the picture
BODY_WEIGHTS = "mvc"  # the body's harmonic weights: "mvc" (mean-value, from the photo's triangles) | "cot" | "uniform".
# Uniform weights soaked a front view's short shoulders into a thin squeezed band right under the neckline (the
# template's deep U pinned to a shallow photo neck); by the photo's geometry the squeeze spreads over the shoulders:
# squeezed px dfe2 2320 -> 446, 69f8 5692 -> 1660, 9129 3034 -> 1613, b9b8 F 90 -> 98
BODY_INSIDE = "tutte"  # the body's inside: "tps" (thin-plate through the seam points) | "tutte" (harmonic)
BODY_ORDER = ("neckL", "shoulderL", "armpitL", "botL", "botR", "armpitR", "shoulderR", "neckR")
BODY_CHORD = {"shoulderL", "armpitL", "botL", "botR", "armpitR", "shoulderR"}  # runs starting here: covers freed


ARM_BESIDE_PX = 6  # px out from a side vertex where a hanging arm's px lie


def _arm_beside(P: np.ndarray, cx: float, labels, codes, d: int = ARM_BESIDE_PX) -> np.ndarray:
    """Per side vertex: an arm piece's px lie just outside it, away from the body's middle `cx` (the arm hangs beside
    the body) rather than inside / below it (a forearm across the body)."""
    h, w = labels.shape
    out = np.zeros(len(P), bool)
    for i, (x, y) in enumerate(P):
        s = -1 if x < cx else 1
        hit = False
        for dd in range(2, d + 1, 2):
            xx, yy = int(round(x + s * dd)), int(round(y))
            if 0 <= xx < w and 0 <= yy < h and labels[yy, xx] in codes:
                hit = True
                break
        out[i] = hit
    return out


BODY_CYL = 1.04  # the torso a cylinder seen front / back on: its half width over the silhouette's (None: flat).
# The person's own step-3 grids (2026-12-10, gen0040 / 0043 / 0049 / 0035 F) keep the columns widest at the middle and
# narrowing toward both sides (side / middle cell width 0.29-0.66), where the machine's flat fit spread them evenly
# (1.03-1.15): the cloth turns away from the camera there. The inside is solved with weights from the torso unwrapped
# round that cylinder; the seams stay pinned by the photo's own lengths, on the edge. 1.04: 0.52-0.77, fit scores of
# 65 F / B as before (29 ok vs 30: 3 at the shoulder_wing / warp_spot line, 2 more pass); 1.1: 0.64-0.85.
# Tried, worse: the hem / neck runs laid by their unwrapped length (hem corners stretched > 4x, cfe0 F 100 -> 86);
# the whole fit (seams too) on the unwrapped photo (13k px unprinted, 30 ok -> 6); the shoulders unwrapped over a
# lying cylinder for their weights (10 lost: shoulder_wing / neck checks; _level_runs already squeezes them)
CYL_SMOOTH = 0.12  # the silhouette's per-row centre / half width smoothed over this share of the piece's height
CYL_UMAX = 0.985  # asin carried on as a line past this |u| (the cylinder's very edge would stretch without end)
CYL_RAMP = (1.0, 1.5)  # the unwrap fades in between these shares of the way from the neck's bottom (0) to the armpits
# (1): started at the neck it winged the shoulder rows up (shoulder_wing 24-40 px)


def _form_photo(photo: np.ndarray, outline: np.ndarray, marks: dict) -> np.ndarray:
    """The photo points the body's inside weights are taken on: unwrapped round the torso's cylinder (BODY_CYL),
    ramped in from the armpits down. No armpit below the neck (landmarks out of order, a torso cut by the frame):
    nothing to ramp from, the points as they are - unwrapping the shoulders too winged the rows round the neck."""
    if not BODY_CYL:
        return photo
    y_nk = (float(marks["neckL"][1]) + float(marks["neckR"][1])) / 2
    y_ap = (float(marks["armpitL"][1]) + float(marks["armpitR"][1])) / 2
    if y_ap <= y_nk + 4:
        return photo
    return _cyl_unwrap(photo, outline, BODY_CYL, ramp=(y_nk + CYL_RAMP[0] * (y_ap - y_nk),
                                                       y_nk + CYL_RAMP[1] * (y_ap - y_nk)))


def _cyl_unwrap(P: np.ndarray, outline: np.ndarray, k: float, ramp: tuple[float, float] | None = None) -> np.ndarray:
    """Photo points with x unwrapped round an upright cylinder: per row the silhouette's centre c and half width w
    (from the piece's `outline`, smoothed), x' = c + k w asin((x - c) / (k w)). Lengths near the sides count for
    more, so a fit laid by length on x' foreshortens the template's sides in the photo, as cloth turning away does."""
    from scipy.ndimage import median_filter, uniform_filter1d
    P = np.asarray(P, np.float64)
    O = np.asarray(outline, np.float64)
    y0, y1 = float(O[:, 1].min()), float(O[:, 1].max())
    ys = np.arange(np.floor(y0), np.ceil(y1) + 1)
    lo = np.full(len(ys), np.nan)
    hi = np.full(len(ys), np.nan)
    # the outline's crossings of each row (edges, not just its vertices: a long straight side has few)
    A, B = O, np.roll(O, -1, axis=0)
    for i, y in enumerate(ys):
        s = (A[:, 1] - y) * (B[:, 1] - y) <= 0
        dy = B[s, 1] - A[s, 1]
        t = np.where(np.abs(dy) > 1e-9, (y - A[s, 1]) / np.where(np.abs(dy) > 1e-9, dy, 1), 0.5)
        xs = A[s, 0] + t * (B[s, 0] - A[s, 0])
        if len(xs):
            lo[i], hi[i] = xs.min(), xs.max()
    ok = ~np.isnan(lo)
    if ok.sum() < 4:
        return P.copy()
    lo = np.interp(ys, ys[ok], lo[ok])
    hi = np.interp(ys, ys[ok], hi[ok])
    win = max(3, int(CYL_SMOOTH * len(ys)) | 1)
    # a hand on a hip, a notch: the median first, then a mean so the centre / width change smoothly down the body
    c = uniform_filter1d(median_filter((lo + hi) / 2, win, mode="nearest"), win, mode="nearest")
    w = uniform_filter1d(median_filter((hi - lo) / 2, win, mode="nearest"), win, mode="nearest")
    cy = np.interp(P[:, 1], ys, c)
    a = k * np.maximum(np.interp(P[:, 1], ys, w), 1.0)
    out = P.copy()
    x2 = cy + a * _asin_lin((P[:, 0] - cy) / a)
    if ramp is not None:
        # none of it at the neck / shoulders (their rows are laid by _level_runs: unwrapped there too the shoulder rows
        # winged up round the neck), all of it from the armpits down
        y0, y1 = ramp
        f = np.clip((P[:, 1] - y0) / max(y1 - y0, 1.0), 0.0, 1.0)
        x2 = P[:, 0] + (f * f * (3 - 2 * f)) * (x2 - P[:, 0])
    out[:, 0] = x2
    return out


def _asin_lin(u: np.ndarray, umax: float | None = None) -> np.ndarray:
    """asin(u), carried on as a straight line (its slope at ±umax) past ±umax: a point beyond the smoothed silhouette
    (a hem flaring out, a hand on the hip) keeps its own place instead of all of them clamped onto one (they were:
    13k px of a front left unprinted)."""
    umax = CYL_UMAX if umax is None else umax
    u = np.asarray(u, np.float64)
    au = np.abs(u)
    slope = 1.0 / np.sqrt(1 - umax * umax)
    return np.sign(u) * np.where(au <= umax, np.arcsin(np.minimum(au, umax)), np.arcsin(umax) + (au - umax) * slope)


def body_harmonic_fit(polygon, box, mesh, piece: str, labels) -> np.ndarray | None:
    """A body piece's harmonic fit: its photo boundary cut at the landmarks (neck ends, shoulder tips, armpits, hem
    corners), each run laid on the template's same run by length, covered stretches (far off a straight run's
    chord) left free, the inside solved as a harmonic map. None when a landmark is missing."""
    from fullprint.layers import NAMES
    tris, photo = mesh.tris(), mesh.verts()
    tl = _template_loop(polygon, box)
    if tl is None:
        return None
    lt = _body_landmarks_template(tl)
    loop = _boundary_loop(tris)
    if lt is None or len(loop) < 16:
        return None
    xy = photo[loop]
    lp = _body_landmarks_photo(xy, labels, NAMES.index(_base(piece)) + 1, tl, lt)
    if lp is None:
        return None
    n, m = len(loop), len(tl)
    # both loops the same way round (by the landmarks' order)
    def cyc(order, pos):
        idx = [pos[k] for k in order]
        return all(((idx[(i + 1) % 8] - idx[i]) % N) < ((idx[(i + 2) % 8] - idx[i]) % N) for i in range(8))
    covered = lp.pop("_covered", np.zeros(n, bool))
    framed = lp.pop("_framed", np.zeros(n, bool))
    scale = lp.pop("_scale", None)
    wscale = lp.pop("_wscale", None)
    if FRAMED_BY_WIDTH and wscale:
        scale = wscale
    armnear = lp.pop("_armnear", np.zeros(n, bool))
    lp.pop("_hem", None)
    hoodneck = HOOD_NECK_FREE and _base(piece) == "F" and lp.pop("_hoodneck", False)
    lp.pop("_hoodneck", None)
    hoodnear = lp.pop("_hoodnear", np.zeros(n, bool))
    if HOOD_BACK_FREE and _base(piece) == "B":
        # a back under a hood hanging down it: the edge along the hood is the hood's own edge lying over the back, not
        # a seam - the neckline (and the shoulders' inner part) is under it. Pinned as the neckline, the template's
        # shoulders were pulled up into the hood's V tips (the person, 2026-12-11: "mũ che đi chứ có phải đường may
        # đâu"; gen0059 B 0). Free, placed by the smooth map through the seen seams
        covered = covered | hoodnear
    covered = covered | framed
    N = m
    if not cyc(BODY_ORDER, lt):
        tl = tl[::-1].copy()
        lt = {k: m - 1 - v for k, v in lt.items()}
        if not cyc(BODY_ORDER, lt):
            return None
    N = n
    if not cyc(BODY_ORDER, lp):  # the photo's loop the other way round
        loop, xy = loop[::-1].copy(), xy[::-1].copy()
        covered, framed, armnear = covered[::-1].copy(), framed[::-1].copy(), armnear[::-1].copy()
        lp = {k: n - 1 - v for k, v in lp.items()}
        if not cyc(BODY_ORDER, lp):
            return None  # the photo's landmarks out of order: unsure
    # the torso's form (the person's grids, BODY_CYL): the seams stay pinned by the photo's own lengths (on the edge),
    # the inside's weights come from the torso unwrapped round a cylinder - the columns narrow toward the sides
    wphoto = _form_photo(photo, xy, {k: xy[lp[k]] for k in ("neckL", "neckR", "armpitL", "armpitR")})
    hood_ws = (wscale or scale) if hoodneck else None
    if hoodneck and not hood_ws:
        hoodneck = False
    hood_tgt, hood_f = None, {}
    if hoodneck:
        # the hood's edge covers the neckline and the shoulders' inner part: each shoulder run shows only its part from
        # the shoulder tip, as long as the body's scale makes it; the hood's edge is laid on the rest of the template's
        # top edge (that hidden shoulder part, the neckline, the other's), a hidden margin below it
        # how much of each shoulder the hood covers: the edge's ends are this much wider (at the body's scale) than
        # the template's neck points; by the shoulder runs' lengths it read none on a drop-shoulder hoodie (69f8)
        chord = float(np.hypot(*(xy[lp["neckL"]] - xy[lp["neckR"]]))) / hood_ws
        t_neck = float(np.hypot(*(tl[lt["neckL"]] - tl[lt["neckR"]])))
        hid = max(0.0, (chord - t_neck) / 2)
        for k, (t0, t1) in {"neckL": (lt["neckL"], lt["shoulderL"]),
                            "shoulderR": (lt["shoulderR"], lt["neckR"])}.items():
            hood_f[k] = 1.0 - min(HOOD_NECK_MAX, hid / max(_arclen(tl[_span(m, t0, t1)]), 1e-9))
        shR = tl[_span(m, lt["shoulderR"], lt["neckR"])]
        shL = tl[_span(m, lt["neckL"], lt["shoulderL"])]
        a_ = _along(shR, np.linspace(hood_f["shoulderR"], 1, 40))
        b_ = tl[_span(m, lt["neckR"], lt["neckL"])]
        c_ = _along(shL, np.linspace(0, 1 - hood_f["neckL"], 40))
        hood_tgt = np.r_[a_, b_[1:-1], c_]
        margin = HOOD_NECK_HIDE * float(tl[:, 1].max() - tl[:, 1].min())
        hood_tgt = hood_tgt.copy()
        ln_ = np.r_[0, np.cumsum(np.hypot(*np.diff(hood_tgt, axis=0).T))]
        ramp = np.minimum(1.0, np.minimum(ln_, ln_[-1] - ln_) / max(0.1 * ln_[-1], 1e-9))
        hood_tgt[:, 1] += margin * ramp
    def solve(comb, rows=None):
        val = np.zeros((len(photo), 2))
        fixed = []
        size = float(np.hypot(*(xy.max(0) - xy.min(0))))
        armcodes = [NAMES.index(c) + 1 for c in ("L", "R", "cuff")]
        cut = set()  # bottom corners whose side is only partly seen: not pinned as the template's hem corner
        for i, k in enumerate(BODY_ORDER):
            k2 = BODY_ORDER[(i + 1) % 8]
            pid = _span(n, lp[k], lp[k2])
            tgt = tl[_span(m, lt[k], lt[k2])]
            P = xy[pid]
            if FRAMED_PARTIAL and k in ("armpitL", "botR") and scale and len(tgt) > 2:
                # a side whose lower end is not the hem corner: the photo's frame cuts it (a tee's hem out of the
                # picture) or, without a hem run, an arm / a pocket hides the corner (gen0023: the left side ends at
                # the sleeve and the pocket ~60 px above the hem). Only its seen length of the template's side, from
                # the armpit; pinned whole, the template's side was squeezed into the seen stretch (F a funnel, 0.87)
                low = pid[-1] if k == "armpitL" else pid[0]
                hidden = framed[low]
                if hidden:
                    f = min(FRAMED_SEEN_MAX, _arclen(P) / max(_arclen(tgt) * scale, 1e-9))
                    tgt = _along(tgt, np.linspace(0, f, len(tgt)) if k == "armpitL" else np.linspace(1 - f, 1, len(tgt)))
                    cut.add(int(low))
            if hoodneck and k == "neckR":
                tgt = hood_tgt
            elif hoodneck and k in hood_f and len(tgt) > 2:
                f_ = hood_f[k]
                tgt = _along(tgt, np.linspace(1 - f_, 1, len(tgt)) if k == "neckL" else np.linspace(0, f_, len(tgt)))
            keep = np.ones(len(pid), bool)
            if k in BODY_CHORD and len(pid) > 2:
                a, b = P[0], P[-1]
                d = b - a
                ln = max(float(np.hypot(*d)), 1e-9)
                dev = np.abs((P[:, 0] - a[0]) * d[1] - (P[:, 1] - a[1]) * d[0]) / ln
                keep = dev <= BODY_FREE * size
                if BODY_MONOTONE:
                    # a seam runs one way along its chord; where the outline turns back (fingers of a hand on the hip,
                    # a strand of hair) it is something in front: free until it passes its furthest point again
                    t = ((P - a) @ d) / ln
                    keep &= t >= np.maximum.accumulate(t) - BODY_BACK * size
                keep[[0, -1]] = True
            keep[[0, -1]] = True
            keep &= ~covered[pid]
            if k == "botL" and cut:
                keep &= ~np.isin(pid, list(cut))
            if k in ("armpitL", "botL", "botR"):  # the sides and the hem: an arm lying over them is no seam
                inner = np.ones(len(pid), bool)
                inner[[0, -1]] = False
                over = armnear[pid] & inner
                if k != "botL":
                    # an arm hanging BESIDE the body (its px just outside the side, away from the body's middle) does
                    # not cover the side seam - it ends where the arm begins: pinned (left free, a hoodie's flared lower
                    # sides mapped past the template's box: 9.4k px of F unprinted)
                    over &= ~_arm_beside(P, xy[:, 0].mean(), labels, armcodes)
                keep &= ~over
            if keep.sum() < 2:
                continue
            Q = P[keep]
            # by where each kept point lies along the whole run: a covered end (the pocket over the hem's left
            # corner, gen0023) is still part of the run. By the kept points' own length the first one seen was laid
            # on the template's far corner (F twisted into a funnel, coverage 0.87)
            t = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
            if RUN_SHARE_WHOLE:
                # a covered END still takes its share of the run (straight across, as a covered middle does):
                # by the kept points alone the first one seen next to the other corner was laid on this corner
                lead = float(np.hypot(*(Q[0] - P[0])))
                t = (lead + t) / max(lead + t[-1] + float(np.hypot(*(P[-1] - Q[-1]))), 1e-9)
            else:
                t = t / max(t[-1], 1e-9)
            if k in comb:
                # the shoulder and the armhole as one run, the neck's bottom row level across it (_level_runs)
                val[loop[pid[keep]]] = comb[k][keep]
            elif hoodneck and k == "neckR" and HOOD_NECK_MODE == "flat":
                # as the reference draws it (gen0023: F39..F45 level right under the edge, F29..F31 hidden): on the
                # template the edge runs level just below the neckline's dip and rises onto the hidden shoulders only
                # near its ends; laid across by x. On the neckline itself the rows under it bowed up along its U
                dip = float(tl[_span(m, lt["neckR"], lt["neckL"]), 1].max()) + HOOD_NECK_HIDE * float(
                    tl[:, 1].max() - tl[:, 1].min())
                g = hood_tgt.copy()
                ln_ = np.r_[0, np.cumsum(np.hypot(*np.diff(g, axis=0).T))]
                ramp = np.clip(np.minimum(ln_, ln_[-1] - ln_) / max(HOOD_FLAT_END * ln_[-1], 1e-9), 0, 1)
                g[:, 1] = g[:, 1] + (np.maximum(g[:, 1], dip) - g[:, 1]) * ramp
                val[loop[pid[keep]]] = _across(g, Q)
            elif hoodneck and k == "neckR":
                # across, not along: the hood's edge is a shallow curve, the template's top a deep neckline between
                # flat shoulders - laid by length the neckline took most of the edge's width (as wide as before)
                val[loop[pid[keep]]] = _across(tgt, Q)
            else:
                val[loop[pid[keep]]] = _along(tgt, t)
            fixed += loop[pid[keep]].tolist()
        fixed = np.unique(np.asarray(fixed))
        # covered stretches: left free they collapse onto the next fixed run (a notch's Neumann edge); placed by a
        # smooth photo -> template map through the fixed ones instead
        from scipy.interpolate import RBFInterpolator
        src = fixed[:: max(1, len(fixed) // 300)]
        f = RBFInterpolator(photo[src], val[src], kernel="thin_plate_spline", smoothing=1.0)
        if BODY_INSIDE == "tps":
            # the whole inside by the same smooth map (a front body is near-affine): rows stay straight round a covered
            # notch (a forearm across), where the Tutte solve bent them; the seam vertices keep their exact points
            out = f(photo)
            out[fixed] = val[fixed]
            return out
        rest = np.setdiff1d(loop, fixed)
        if len(rest):
            val[rest] = f(photo[rest])
            fixed = np.r_[fixed, rest]
        def tut(v, fx):
            return _tutte(tris, v, fx) if BODY_WEIGHTS == "uniform" else _tutte_w(tris, v, fx, wphoto, BODY_WEIGHTS)
        out = tut(val, fixed)
        if rows is not None:
            # the rows from the neck's bottom down to the armpits run parallel to the chest's (_straight_rows): those
            # vertices' template y set, the rest (the shoulders above, the body below) solved again round them
            idx, yv = rows
            idx = np.setdiff1d(idx, loop)
            if len(idx):
                v2 = out.copy()
                v2[idx, 1] = yv[np.searchsorted(rows[0], idx)]
                out = tut(v2, np.union1d(fixed, idx))
        return out

    T = solve({})
    # not under a hood seen from behind: its run along the back is no neckline (gen0018 B: 84 -> 34); a back neck
    # (gen0020 B, a tee) has the same pull
    hood = (hoodneck and not HOOD_LEVEL) or (_base(piece) == "B" and (labels == NAMES.index("hood") + 1).any())
    if BODY_ARMHOLE_LEVEL and T is not None and not hood:
        comb = _level_runs(T, photo, xy, lp, tl, lt, by_row=ARMHOLE_BY_ROW and _base(piece) == "F")
        if comb:
            T = solve(comb)
            if STRAIGHT_ROWS and _base(piece) == "F":
                rows = _straight_rows(T, photo, xy, lp, tl, lt)
                if rows is not None:
                    T = solve(comb, rows)
    return T


STRAIGHT_ROWS = False  # a front's rows from the neck's bottom to the armpits laid parallel to the chest's (the person,
# 2026-12-10: "lỗi ở cổ": by the harmonic map alone the rows under the collar bowed after the neckline's U)


def _straight_rows(T, photo, xy, lp, tl, lt):
    """(vertex ids sorted, template y) for the vertices between the neck's bottom and the armpits' row: each the
    template y of the row through it, every row shaped like the armpits' row of T and spaced as _row_shares spaces
    them on the armhole (evenly from the neck's bottom, with a share of T's own middle). None when not found."""
    r = _rows_of(T, photo, xy, lp, tl, lt)
    if r is None:
        return None
    p_nb, y_nb, y_ap, row_x, row_y, fy = r
    # every row shaped like a chest row (as neck_pull judges them), not the armpits' row: that one dips at the sides
    # into the armholes, and rows like it bowed up under the neck
    ch = _rows_of(T, photo, xy, lp, tl, lt, level=y_nb + STRAIGHT_CHEST * float(np.ptp(tl[:, 1])))
    sx, sy = (ch[3], ch[4]) if ch is not None else (row_x, row_y)
    def rowf(x):
        return np.interp(x, sx, sy)
    x_c = p_nb[0]
    y0, y1 = p_nb[1], float(np.interp(x_c, row_x, row_y))
    if y1 - y0 < 4:
        return None
    yc = photo[:, 1] - (rowf(photo[:, 0]) - rowf(x_c))
    ins = (photo[:, 0] >= max(row_x.min(), sx.min())) & (photo[:, 0] <= min(row_x.max(), sx.max())) & (yc >= y0) & (yc <= y1)
    idx = np.flatnonzero(ins)
    if len(idx) < 8:
        return None
    yt = y_nb + (y_ap - y_nb) * (yc[idx] - y0) / (y1 - y0)
    yf = fy(np.full(len(idx), x_c), yc[idx])
    yt = np.where(np.isfinite(yf), (1 - ARMHOLE_ROW_MIX) * yt + ARMHOLE_ROW_MIX * yf, yt)
    # eased into T by the piece's edge: the armhole keeps its own points, a hard switch kinked the rows there
    from scipy.spatial import cKDTree
    edge = np.ones(len(xy), bool)
    edge[_span(len(xy), lp["neckR"], lp["neckL"])] = False  # not the neckline: right under it is where rows bowed
    d, _ = cKDTree(xy[edge]).query(photo[idx])
    w = np.clip(d / max(STRAIGHT_EASE * float(row_x.max() - row_x.min()), 1e-9), 0, 1)
    w = w * w * (3 - 2 * w)
    yt = w * yt + (1 - w) * T[idx, 1]
    return idx, yt


STRAIGHT_CHEST = 0.3  # _straight_rows: the rows shaped like the row this share of the piece's height under the neck
STRAIGHT_EASE = 0.12  # _straight_rows: eased into the fit over this share of the body's width from its edge


def _rows_of(T, photo, xy, lp, tl, lt, level=None):
    """The neck's bottom (photo point, template y), the armpits' template y, the armpits' row on the photo by the
    fit T (x, y), and T's template y as a function of the photo point. None when not found."""
    from scipy.interpolate import LinearNDInterpolator
    n, m = len(xy), len(tl)
    tn = tl[_span(m, lt["neckR"], lt["neckL"])]
    pn = xy[_span(n, lp["neckR"], lp["neckL"])]
    if len(tn) < 3 or len(pn) < 3:
        return None
    ta = np.r_[0, np.cumsum(np.hypot(*np.diff(tn, axis=0).T))]
    i = int(np.argmax(tn[:, 1]))
    if not 0 < i < len(tn) - 1:
        return None
    p_nb = _along(pn, np.array([ta[i] / max(ta[-1], 1e-9)]))[0]
    y_nb = float(tn[i, 1])
    y_ap = float((tl[lt["armpitL"], 1] + tl[lt["armpitR"], 1]) / 2)
    if y_ap <= y_nb:
        return None
    fy = LinearNDInterpolator(photo, T[:, 1])
    xs = np.arange(np.floor(photo[:, 0].min()), np.ceil(photo[:, 0].max()) + 1, 4.0)
    ys = np.arange(p_nb[1], photo[:, 1].max() + 1, 2.0)
    X, Y = np.meshgrid(xs, ys)
    V = fy(X, Y)
    hit = np.isfinite(V) & (V >= (y_ap if level is None else level))
    has = hit.any(0)
    if has.sum() < 3:
        return None
    row_y, row_x = ys[np.argmax(hit, 0)][has], xs[has]
    if not row_x.min() <= p_nb[0] <= row_x.max():
        return None
    return p_nb, y_nb, y_ap, row_x, row_y, fy


def _across(tgt: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Points of polyline tgt for the points Q, matched by where each lies across its own end-to-end chord."""
    def u(P):
        d = P[-1] - P[0]
        return np.maximum.accumulate(((P - P[0]) @ d) / max(float(d @ d), 1e-9))
    ut, uq = u(tgt), np.clip(u(Q), 0, 1)
    ut = ut + np.arange(len(ut)) * 1e-9  # strictly rising for interp
    return np.c_[np.interp(uq, ut, tgt[:, 0]), np.interp(uq, ut, tgt[:, 1])]


HOOD_NECK_MODE = "across"  # with HOOD_NECK_FREE, the hood's edge on the template: "across" (onto the template's top
# edge by x: neck 1.07-1.3 wide, rows under it bowed up 0.10-0.14) | "flat" (level below the neckline, rising at its
# ends, as the reference draws it: neck 0.74-0.97 wide but rows bowed 0.13-0.20, 69f8 flips 0.75-1.5k px)
HOOD_FLAT_END = 0.15  # "flat": the share of the edge at each end that rises onto the shoulder
HOOD_NECK_FREE = False  # a body's neck run along a hood is the hood's edge, not the neckline: only its dip pinned
HOOD_LEVEL = False  # ... and the neck's bottom row levelled (_level_runs) as an open neck's
HOOD_NECK_MAX = 0.8  # ... covering at most this share of each shoulder
HOOD_NECK_HIDE = 0.01  # ... the edge at least this share of the piece's height under the template's top edge
BODY_ARMHOLE_LEVEL = True  # the shoulder + armhole laid so the neck's bottom row runs across the body like the chest's
ARMHOLE_LEVEL_MIN = 0.1  # ... the template above that row on at least this share of the photo's shoulder + armhole


def _level_runs(T, photo, xy, lp, tl, lt, by_row: bool = False) -> dict:
    """A front view's shoulders turn away from the camera, so on the photo they read short. Pinned by length, the
    template's deep neckline on the shallow photo neck pulled the rows under the neck up in the middle (F42 tall, up
    to the collar) - the person: the squeeze belongs ABOVE the neck's bottom (gen0023, dfe2). The template row at the
    neckline's bottom is laid on the photo like the armpits' row of the first fit T (its shape, moved up through the
    photo neck's bottom); each side's run neck end -> shoulder tip -> armpit is cut where that row meets it and each
    part laid on the template's by length. {run start key: template points of its vertices} for both sides' shoulder
    and armhole runs, {} when the neck has no dip or the row is not found."""
    from scipy.interpolate import LinearNDInterpolator
    n, m = len(xy), len(tl)
    tn = tl[_span(m, lt["neckR"], lt["neckL"])]
    pn = xy[_span(n, lp["neckR"], lp["neckL"])]
    if len(tn) < 3 or len(pn) < 3:
        return {}
    ta = np.r_[0, np.cumsum(np.hypot(*np.diff(tn, axis=0).T))]
    i = int(np.argmax(tn[:, 1]))
    if not 0 < i < len(tn) - 1:
        return {}  # the bottom at an end: no neckline dip
    p_nb = _along(pn, np.array([ta[i] / max(ta[-1], 1e-9)]))[0]
    y_nb = float(tn[i, 1])
    y_ap = float((tl[lt["armpitL"], 1] + tl[lt["armpitR"], 1]) / 2)
    if y_ap <= y_nb:
        return {}
    # the armpits' row on the photo by the first fit: for each photo x, the first y below the neck's bottom where
    # the template's y reaches it
    fy = LinearNDInterpolator(photo, T[:, 1])
    xs = np.arange(np.floor(photo[:, 0].min()), np.ceil(photo[:, 0].max()) + 1, 4.0)
    ys = np.arange(p_nb[1], photo[:, 1].max() + 1, 2.0)
    X, Y = np.meshgrid(xs, ys)
    V = fy(X, Y)
    hit = np.isfinite(V) & (V >= y_ap)
    has = hit.any(0)
    if has.sum() < 3:
        return {}
    row_y = ys[np.argmax(hit, 0)][has]
    row_x = xs[has]
    if not row_x.min() <= p_nb[0] <= row_x.max():
        return {}
    shift = float(np.interp(p_nb[0], row_x, row_y)) - p_nb[1]

    def below(Q):  # + = below the level row through the neck's bottom
        return Q[:, 1] - (np.interp(Q[:, 0], row_x, row_y) - shift)

    out = {}
    for k1, k2, k3 in (("neckL", "shoulderL", "armpitL"), ("armpitR", "shoulderR", "neckR")):
        cid = _span(n, lp[k1], lp[k3])
        Pc = xy[cid]
        tc = np.r_[0, np.cumsum(np.hypot(*np.diff(Pc, axis=0).T))]
        tc = tc / max(tc[-1], 1e-9)
        Tc = tl[_span(m, lt[k1], lt[k3])]
        a = _level_cut(below(Pc), tc, Tc, y_nb)
        if a is None:
            continue
        if by_row:
            a = _row_shares(a, Pc, below(Pc), Tc, y_nb, y_ap, fy, p_nb[0], row_x, row_y, p_nb[1])
        cut = int(np.flatnonzero(cid == lp[k2])[0])
        out[k1] = _along(Tc, a[: cut + 1])
        out[k2] = _along(Tc, a[cut:])
    return out


ARMHOLE_ROW_MIX = 0.3  # "even" mixed with this share of the first fit's middle
ARMHOLE_ROW_STEP = 2.0  # _row_shares: steps along the run kept within [1/k, k] of the steps by length (0: off)
SHOULDER_BY_ROW = 0.0  # _row_shares: the part above the neck's bottom row this much by row too (0: by length)
SHOULDER_ALTS = (0.15, 0.3, 0.5)  # grid_auto tries a front's machine fit with these too and keeps the best lattice:
# one share for every sample traded a gull wing (dfe27) against rows bowed up under the neck (b9b8)
ARMHOLE_BY_ROW = True  # a FRONT's armhole below the neck's bottom row laid by rows (_row_shares), not by length (2026-12-09:
# machine fronts passing 15 -> 19 of 26; gen0019 F 98 -> 87, a 1.6k px squeezed spot at the armhole's top. Backs keep
# the length: gen0020 B folded 6 cells, gen0030 / gen0033 B swung to a sag)


def _row_shares(a, P, h, tgt, y_nb, y_ap, fy, x_c, row_x, row_y, y_nb_px=None):
    """The run's points below the level row onto the template run by ROW, not by length: each photo point takes the
    template y of the row through it, every row shaped like the armpits' row of the first fit, shifted down the
    body's middle. By length, the armhole's rounded top took the rows just under the
    neck down at the sides, a W round the collar with the neck's dip (neck_sag: stripes hugging the collar on
    dfe27 / gen0029, 2026-12-09). `a`: the template arc shares by _level_cut, kept where a row is not found."""
    def rowf(x):
        return np.interp(x, row_x, row_y)
    yc = P[:, 1] - (rowf(P[:, 0]) - rowf(x_c))  # the same row's height down the middle
    # the rows down the middle: evenly spaced from the neck's bottom (template y_nb) to the armpits' row (y_ap), with a
    # share of the first fit's own (read off it alone the rows overshot and bowed up, neck_pull: the first fit's
    # middle sags under the neck itself; evenly alone they still sagged on dfe27 / gen0029)
    y0, y1 = y_nb_px, rowf(x_c)
    yt = y_nb + (y_ap - y_nb) * (yc - y0) / max(y1 - y0, 1e-9)
    yf = fy(np.full(len(P), x_c), yc)
    yt = np.where(np.isfinite(yf), (1 - ARMHOLE_ROW_MIX) * yt + ARMHOLE_ROW_MIX * yf, yt)
    ta = np.r_[0, np.cumsum(np.hypot(*np.diff(tgt, axis=0).T))]
    ta = ta / max(ta[-1], 1e-9)
    down = tgt[-1, 1] >= tgt[0, 1]  # the run goes down to the armpit (else up from it)
    o = np.arange(len(tgt)) if down else np.arange(len(tgt))[::-1]
    yo = np.maximum.accumulate(tgt[o, 1])
    lo = np.flatnonzero(yo >= y_nb)
    if len(lo) < 2:
        return a
    yu, su = yo[: lo[0] + 1], ta[o][: lo[0] + 1]  # the part above the neck's bottom: neck end, shoulder, armhole top
    yo, so = yo[lo[0]:], ta[o][lo[0]:]
    yo = yo + np.arange(len(yo)) * 1e-9
    ok = np.isfinite(yt) & (h >= 0) & (yt > y_nb) & (yt < min(y_ap, yo[-1]))
    if ok.sum() < 3:
        return a
    out = a.copy()
    out[ok] = np.interp(yt[ok], yo, so)
    if SHOULDER_BY_ROW and len(yu) >= 2:
        # above the level row too: the rows beside the neck at the height the rows below them set (evenly spaced, the
        # same step), so a shoulder row's outer end lies level with its inner end instead of crowding at the shoulder's
        # tip (shoulder_wing: a gull wing round the collar on dfe27 / cfe0, 2026-12-09)
        yup = y_nb + (y_ap - y_nb) * (yc - y0) / max(y1 - y0, 1e-9)
        yu = yu + np.arange(len(yu)) * 1e-9
        up = (h < 0) & np.isfinite(yup) & (yup > yu[0]) & (yup < y_nb)
        if up.sum() >= 2:
            out[up] = (1 - SHOULDER_BY_ROW) * out[up] + SHOULDER_BY_ROW * np.interp(yup[up], yu, su)
    out = np.maximum.accumulate(out) if a[-1] >= a[0] else np.minimum.accumulate(out)
    if ARMHOLE_ROW_STEP:
        # each step along the run within [1/k, k] of its step by length: unclamped, rows crowded at the armhole's
        # top folded the lattice (gen0014 F: 20 folded cells -> 0)
        k = ARMHOLE_ROW_STEP
        da, dl = np.diff(out), np.diff(a)
        lo_, hi_ = np.minimum(dl / k, dl * k), np.maximum(dl / k, dl * k)
        tot = a[-1] - a[0]
        for _ in range(30):  # clipped, then rescaled to keep both ends: again until both hold
            da = np.clip(da, lo_, hi_)
            if abs(da.sum()) <= 1e-12 or abs(da.sum() - tot) <= 1e-9 * max(abs(tot), 1.0):
                break
            free = (da > lo_ + 1e-15) & (da < hi_ - 1e-15)
            short = tot - da.sum()
            if free.any() and abs(da[free].sum()) > 1e-15:
                da[free] = da[free] * (1 + short / da[free].sum())
            else:
                da = da * tot / da.sum()
        da = np.clip(da, lo_, hi_)
        out = a[0] + np.r_[0, np.cumsum(da)]
    return np.clip(out, 0, 1)


def _level_cut(h, t, tgt, y_nb):
    """A run's photo points (h: + below the level row, t: arc share) onto the template run tgt: the template's
    y_nb at the photo's first point below the row, each part by length. Runs from the armpit up read top first."""
    flip = tgt[0, 1] > tgt[-1, 1]
    hq = h[::-1] if flip else h
    tq = (1 - t[::-1]) if flip else t
    tg = tgt[::-1] if flip else tgt
    a_t_ = np.flatnonzero(tg[:, 1] >= y_nb)
    b = np.flatnonzero(hq >= 0)
    if not len(a_t_) or not len(b) or a_t_[0] in (0, len(tg) - 1):
        return None
    ta = np.r_[0, np.cumsum(np.hypot(*np.diff(tg, axis=0).T))]
    a_t = ta[a_t_[0]] / max(ta[-1], 1e-9)
    # the shoulder's tip already below that row (sloping shoulders): the least share
    a_p = float(np.clip(tq[b[0]], ARMHOLE_LEVEL_MIN, 0.9))
    out = np.where(tq <= a_p, tq * a_t / a_p, a_t + (tq - a_p) * (1 - a_t) / (1 - a_p))
    return (1 - out[::-1]) if flip else out


def harmonic_fit(polygon, box, mesh, piece: str, vis=None, snap: float = 0.08, labels=None):
    """Each mesh vertex's template point (canvas px, (n_verts, 2)): the row-by-row fit (fit_map) as the start, the
    piece's boundary pulled onto the template's visible outline (where it lies within `snap` of the box's size:
    an edge along a hand or an arm over the piece stays free), the inside solved as a harmonic (Tutte) map - with a
    convex outline it folds nowhere, a bent arm too. None when the outline is unusable."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    uv, tris, photo = mesh.uvs(), mesh.tris(), mesh.verts()
    if _base(piece) in ("F", "B"):
        return body_harmonic_fit(polygon, box, mesh, piece, labels) if labels is not None else None
    if _base(piece) in OUTLINE_PIECES:
        if labels is not None and _base(piece) in ARC_PIECES:
            from fullprint.layers import NAMES
            T = arc_fit(polygon, box, mesh, labels, NAMES.index(_base(piece)) + 1)
            if T is not None:
                return T
        if labels is not None and _base(piece) in RULED_PIECES and RULED:
            from fullprint.layers import NAMES
            T = ruled_fit(polygon, box, mesh, labels, NAMES.index(_base(piece)) + 1, NAMES.index("crown") + 1)
            if T is not None:
                return T
        own = None
        if labels is not None and _base(piece) in CAP_PIECES:  # fingers over a cap's brim: their edge left free
            from fullprint.layers import NAMES
            own = NAMES.index(_base(piece)) + 1 if _base(piece) in NAMES else None
        return outline_harmonic_fit(polygon, box, mesh, dart=_base(piece) in DART_PIECES,
                                    dome=_base(piece) in DOME_PIECES, square=_base(piece) in SQUARE_PIECES,
                                    labels=labels, own=own)
    vis = VISIBLE.get(piece, 1.0) if vis is None else vis
    m = fit_map(polygon, box, uv, tris, piece, grid=96, vis=vis)
    outline = visible_outline(polygon, box, vis)
    if m is None or outline is None:
        return None
    lo, hi = uv.min(0), uv.max(0)
    q = (uv - lo) / (hi - lo) * 95
    T0 = np.stack([cv2.remap(m[..., k].astype(np.float32), q[:, :1].astype(np.float32), q[:, 1:].astype(np.float32),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0] for k in (0, 1)], 1)
    loop = _boundary_loop(tris)
    if len(loop) < 8:
        return None
    if labels is not None and piece in ("L", "R"):
        from fullprint.layers import NAMES
        parts_t = sleeve_outline_parts(polygon, box, vis)
        own = NAMES.index(piece) + 1
        arm_l = [NAMES.index(k) + 1 for k in ("F", "B", "collar", "hood")]
        cuff_l = [NAMES.index("cuff") + 1]
        other = NAMES.index("R" if piece == "L" else "L") + 1
        arm, cuff = _photo_parts(photo[loop], _own_cuffs(labels, own, other, cuff_l[0]), own, arm_l, cuff_l)
        if arm:
            arm = _trim_armhole(photo[loop], arm, 1.0)  # up to a sharp turn (a forearm across the body)
            if not cuff:  # a sleeve with no rib (a tee): its opening between the two sharp corners far from the armhole
                cuff = _opening(photo[loop], arm)
            if cuff and parts_t is not None:
                arm = _trim_armhole(photo[loop], arm, _arm_frac(photo[loop], arm, cuff, parts_t))
        if parts_t is not None and arm and cuff and len({*range(arm[0], arm[0] + arm[1])} & {*range(cuff[0], cuff[0] + cuff[1])}) == 0:
            val = T0.copy()
            val[loop] = _segment_targets(photo[loop], T0[loop], parts_t, arm, cuff, vis)
            return _tutte(tris, val, loop)
    proj, pos, dist, _, _ = _project(outline, T0[loop])
    size = float(np.hypot(box[2], box[3]))
    fixed = dist < snap * size
    # keep the order along the outline: unwrap the positions round the loop, a running median irons misreads out
    p = np.unwrap(pos * 2 * np.pi) / (2 * np.pi)
    k = 7
    pad = np.r_[p[-k:] - (p[-1] - p[0] + 1 / len(p)) * 0, p, p[:k]]
    med = np.array([np.median(pad[i:i + 2 * k + 1]) for i in range(len(p))])
    cum = np.r_[0, np.cumsum(np.hypot(*np.diff(np.r_[outline, outline[:1]], axis=0).T))]
    tpos = (med % 1.0) * cum[-1]
    target = np.c_[np.interp(tpos, cum, np.r_[outline[:, 0], outline[0, 0]]),
                   np.interp(tpos, cum, np.r_[outline[:, 1], outline[0, 1]])]
    val = T0.copy()
    val[loop[fixed]] = target[fixed]
    return _tutte(tris, val, loop[fixed])


OUTLINE_PIECES = ("pocket",) + CAP_PIECES  # a cap's crown / brim: their whole outline in sight too  # sewn on top, its whole outline in sight: every edge vertex onto the template's outline


def _corner_idx(pts: np.ndarray) -> list[int]:
    """Indices of the loop's top-left, top-right, bottom-right, bottom-left points (in its own box's fractions)."""
    lo, hi = pts.min(0), pts.max(0)
    q = (pts - lo) / np.maximum(hi - lo, 1e-6)
    x, y = q[:, 0], q[:, 1]
    return [int(np.argmin(x + y)), int(np.argmin(-x + y)), int(np.argmin(-x - y)), int(np.argmin(x - y))]


DART_PIECES = ("crown",)  # a V notch from the top sewn shut (the trucker cap's front)
# not the brim: its U notch is the inner edge sewn onto the crown, not a dart - closed like one the brim's middle tore
# (cap01..04 brim 79-86, a stretched strip down its centre). Its box corners stay its corners: the long outer sides
# are the rim turning back at the cap's sides, which a front view shows short (laying the notch's ends on the photo's
# tips instead was tried: 2-73)
DOME_PIECES = ("crown",)  # a cap's front: a dome, not a flat panel
DOME_DEPTH = 0.9  # the dome's depth over its half width (a half sphere: 1)
DOME_EDGE = 1.15  # the ellipsoid's half axes over the piece's half width / its height: the sides not quite edge-on


def dome_xyz(photo: np.ndarray, depth: float = DOME_DEPTH) -> np.ndarray:
    """The piece's photo points lifted onto half an ellipsoid standing on the piece's bottom edge (the brim seam),
    centred across it: z falls to ~0 at the sides and the top, where the cloth turns away from the camera. A harmonic
    map with this surface's weights squeezes the cells toward the sides and the top - the dome a flat solve (uniform
    Tutte in photo px) never showed (the person, cap crown: "không tạo được hiệu ứng mặt cầu")."""
    P = np.asarray(photo, np.float64)
    lo, hi = P.min(0), P.max(0)
    a = max((hi[0] - lo[0]) / 2 * DOME_EDGE, 1e-6)
    b = max((hi[1] - lo[1]) * DOME_EDGE, 1e-6)
    u = (P[:, 0] - (lo[0] + hi[0]) / 2) / a
    v = (hi[1] - P[:, 1]) / b
    z = depth * a * np.sqrt(np.clip(1 - u * u - v * v, 0, None))
    return np.c_[P, z]


BRIM_CYL = 1.25  # (1.02: the sides squeezed, 82-93; 1.1: 84-97; 1.25: 93-100 on cap01..04) a brim's half width over its visible half width: the rim bent round the head, a cylinder seen front on


def brim_xyz(photo: np.ndarray, edge: float | None = None) -> np.ndarray:
    """The brim's photo points lifted onto an upright cylinder across it (the brim bends round the forehead): z falls
    toward the sides, where the rim turns away, so lengths there count for more - the template's sides are
    foreshortened in the photo instead of the squares spread evenly along the visible rim (rows waved)."""
    edge = BRIM_CYL if edge is None else edge
    P = np.asarray(photo, np.float64)
    lo, hi = P.min(0), P.max(0)
    a = max((hi[0] - lo[0]) / 2 * edge, 1e-6)
    u = (P[:, 0] - (lo[0] + hi[0]) / 2) / a
    z = a * np.sqrt(np.clip(1 - u * u, 0, None))
    return np.c_[P, z]


DART_DEPTH = 0.2  # a notch in a cap piece's outline deeper than this share of its height: a dart, sewn shut


def dart_of(polygon) -> dict | None:
    """The deepest notch of an outline (a trucker cap's front: a V cut down from the top centre, sewn shut into the
    centre seam): {apex, a, b (the two tips), ia, ib (their vertex indices, the notch's vertices between them going
    forward)}, or None when no notch is deeper than DART_DEPTH x the outline's height or it does not open upward."""
    P = np.asarray(polygon, np.float64)
    if len(P) < 6:
        return None
    hull = np.sort(cv2.convexHull(P.astype(np.float32), returnPoints=False).ravel())
    h = max(float(np.ptp(P[:, 1])), 1e-9)
    best = None
    for a, b in zip(hull, np.r_[hull[1:], hull[:1]]):
        if (b - a) % len(P) < 2:
            continue
        k = _far_from_chord(P, int(a), int(b))
        d = P[b] - P[a]
        dist = abs((P[k, 0] - P[a, 0]) * d[1] - (P[k, 1] - P[a, 1]) * d[0]) / max(float(np.hypot(*d)), 1e-9)
        if dist > DART_DEPTH * h and (best is None or dist > best[0]):
            best = (dist, k, int(a), int(b))
    if best is None:
        return None
    _, k, a, b = best
    if P[k, 1] <= max(P[a, 1], P[b, 1]):  # the apex must lie below both tips (y down): a notch from the top
        return None
    n = len(P)
    idx = [(a + i) % n for i in range((b - a) % n + 1)]
    # its two sides: the steep runs of the notch (a flat bit at a tip is the top edge, sewn to the button, and stays)
    steep = [j for j in range(len(idx) - 1)
             if abs(P[idx[j + 1], 1] - P[idx[j], 1]) > 0.5 * abs(P[idx[j + 1], 0] - P[idx[j], 0])]
    if not steep:
        return None
    ia, ib = idx[steep[0]], idx[steep[-1] + 1]
    sides = [[P[idx[j]].tolist(), P[idx[j + 1]].tolist()] for j in steep]
    return {"apex": P[k], "a": P[ia], "b": P[ib], "ia": ia, "ib": ib, "sides": sides, "ha": a, "hb": b}


def _dart_angles(dart: dict) -> tuple[np.ndarray, float, float]:
    """(apex, the notch's start angle s, its angle g): the notch is the ccw wedge [s, s + g] round the apex."""
    A = np.asarray(dart["apex"], np.float64)
    aa = float(np.arctan2(*(dart["a"] - A)[::-1]))
    ab = float(np.arctan2(*(dart["b"] - A)[::-1]))
    am = float(np.arctan2(*((dart["a"] + dart["b"]) / 2 - A)[::-1]))
    tau = 2 * np.pi
    g1 = (ab - aa) % tau
    if (am - aa) % tau < g1:
        return A, aa, g1
    return A, ab, (aa - ab) % tau


DART_SPAN = 1.7  # each side's fabric gathered across this many times the dart's opening (crown: ~ the half width)


def _dart_frame(dart: dict):
    """(apex, up (unit, apex -> the tips' middle), across (unit, +: toward tip a), tan_a, tan_b, span): each side's
    slope (|across| per unit up) and the width its gathering spreads over."""
    A = np.asarray(dart["apex"], np.float64)
    a, b = np.asarray(dart["a"], np.float64), np.asarray(dart["b"], np.float64)
    up = (a + b) / 2 - A
    up /= max(float(np.hypot(*up)), 1e-9)
    n = np.array([-up[1], up[0]])
    if (a - A) @ n < 0:
        n = -n
    ta = ((a - A) @ n) / max((a - A) @ up, 1e-9)
    tb = (-(b - A) @ n) / max((b - A) @ up, 1e-9)
    return A, up, n, max(ta, 0.0), max(tb, 0.0), DART_SPAN * float(np.hypot(*(a - b)))


def dart_close(pts, dart: dict, inverse: bool = False) -> np.ndarray:
    """Sew the dart shut (inverse: open it again), as sewing does: above the apex each side's fabric slides across
    toward the centre line by the notch's half width at its height, the slide fading out linearly over `span`; at
    and below the apex nothing moves. A row stays a row (the person: stripes bent into an arch over the whole front
    when the angles round the apex were stretched instead - a row 800 px below the apex bowed 150 px). A point
    inside the notch goes onto the centre line."""
    A, up, n, ta, tb, L = _dart_frame(dart)
    v = np.asarray(pts, np.float64) - A
    h = v @ up
    t = v @ n
    hp = np.maximum(h, 0.0)
    wa, wb = hp * ta, hp * tb  # the notch's half widths at this height (side a: t > 0)
    if inverse:
        nt = np.where(t >= 0, wa + t * (L - wa) / L, -(wb + (-t) * (L - wb) / L))
    else:
        pa = np.maximum(t - wa, 0.0) * L / np.maximum(L - wa, 1e-6)
        pb = np.maximum(-t - wb, 0.0) * L / np.maximum(L - wb, 1e-6)
        nt = np.where(t >= 0, pa, -pb)
    return A + np.outer(h, up) + np.outer(nt, n)


DART_TIP = 60  # canvas px below the apex the cut line's stroke may reach
DART_NEAR = 24  # canvas px: the least a notch point goes in beside its side near the apex
DART_ALLOWANCE = 45  # canvas px (~4 mm at 300 dpi) of each dart side sewn into the seam, never seen


def dart_snap(pts, dart: dict, allowance: float = DART_ALLOWANCE) -> np.ndarray:
    """Points (canvas px) of a print map that fall in a sewn-shut dart's notch put just inside the fabric beside its
    nearer side (`allowance` px in: the cut edge and its guide line are in the seam), so the photo's centre seam shows
    the two sides meeting - not the notch's print (a strip between them) nor the cut line (the person: "chỗ đường nối
    còn lỗi")."""
    # the cut line is a stroke: its tip runs on past the outline's apex into the fabric below (cap: ~45 px), so the
    # wedge hidden is taken from a point that far below the apex
    A0 = np.asarray(dart["apex"], np.float64)
    up = (np.asarray(dart["a"], np.float64) + np.asarray(dart["b"], np.float64)) / 2 - A0
    up /= max(float(np.hypot(*up)), 1e-9)
    dart = {**dart, "apex": A0 - DART_TIP * up}
    A, s, g = _dart_angles(dart)
    tau = 2 * np.pi
    v = np.asarray(pts, np.float64) - A
    r = np.hypot(v[:, 0], v[:, 1])
    phi = np.arctan2(v[:, 1], v[:, 0])
    w = (phi - s) % tau  # 0..g: in the notch (from its start side to its end side)
    # the allowance as an angle: full at the tips, tapering to nothing at the apex (as the dart's seam does)
    rt = max(float(np.hypot(*(np.asarray(dart["a"], np.float64) - A))), 1.0)
    # near the apex at least DART_NEAR px in, so the cut line (drawn ~10 px thick) never shows where the sides meet
    da = np.clip(np.maximum(allowance / rt, DART_NEAR / np.maximum(r, 1.0)), 0, 1.2)
    # each side's band of 2 da of fabric plus its half of the notch is laid, evenly, on the band's outer half: the
    # cut line and the notch never show, and the print near the seam is squeezed a little rather than repeated
    # (snapping the band onto one line streaked the seam)
    ws = np.where(w > np.pi + g / 2, w - tau, w)  # signed angle from the start side (- out in the fabric)
    a_in = (ws > -2 * da) & (ws < g / 2)
    b_in = (ws >= g / 2) & (ws < g + 2 * da)
    if not (a_in.any() or b_in.any()):
        return np.asarray(pts, np.float64)
    new = phi.copy()
    t = (ws + 2 * da) / (g / 2 + 2 * da)  # 0 at the band's outer edge .. 1 at the notch's middle
    new = np.where(a_in, s - 2 * da + t * da, new)
    t2 = (g + 2 * da - ws) / (g / 2 + 2 * da)
    new = np.where(b_in, s + g + 2 * da - t2 * da, new)
    sel = a_in | b_in
    out = np.asarray(pts, np.float64).copy()
    out[sel] = (A + np.c_[r * np.cos(new), r * np.sin(new)])[sel]
    return out


# outlines far from convex (a cap's brim: a crescent round the U it is sewn on by): both the photo's piece and the
# template's are laid on one square first, then matched through it - a Tutte map straight onto a U folds and ripples
# (cap brims: the stripes waved, swirled at the tips)
SQUARE_PIECES = ("brim", "brimunder")


def _square_side(k: np.ndarray, f: np.ndarray) -> np.ndarray:
    """A point on the unit square's border: side k (0 top, 1 right, 2 bottom, 3 left, going round) at fraction f."""
    return np.select([k[:, None] == 0, k[:, None] == 1, k[:, None] == 2],
                     [np.c_[f, 0 * f], np.c_[1 + 0 * f, f], np.c_[1 - f, 1 + 0 * f]], np.c_[0 * f, 1 - f])


def _loop_square(cum: np.ndarray, ks: list[int]) -> np.ndarray:
    """Each point of a loop (cumulative length `cum`, corners at indices `ks` + [n]) on the unit square's border."""
    n = len(ks) - 1
    out = np.zeros((ks[-1], 2))
    for side in range(4):
        a, b = ks[side], ks[side + 1]
        seg = cum[a:b + 1]
        f = (seg[:-1] - seg[0]) / max(seg[-1] - seg[0], 1e-6)
        out[a:b] = _square_side(np.full(b - a, side), f)
    return out


def _template_mesh(T: np.ndarray, step: float):
    """A triangle mesh of the template outline `T` (its points first, in order, then a grid inside)."""
    from scipy.spatial import Delaunay
    lo, hi = T.min(0), T.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step))
    G = np.c_[gx.ravel(), gy.ravel()]
    cnt = T.astype(np.float32).reshape(-1, 1, 2)
    inside = np.array([cv2.pointPolygonTest(cnt, (float(x), float(y)), True) > step * 0.35 for x, y in G], bool)
    V = np.r_[T, G[inside]]
    tri = Delaunay(V).simplices
    c = V[tri].mean(1)
    keep = np.array([cv2.pointPolygonTest(cnt, (float(x), float(y)), False) >= 0 for x, y in c], bool)
    return V, tri[keep]


def _through_square(S: np.ndarray, tris: np.ndarray, Q: np.ndarray, X: np.ndarray, res: int = 4096) -> np.ndarray:
    """Points `Q` on the unit square mapped through a triangle mesh laid on it (`S` its vertices there, `X` the
    values carried: template px): the triangle holding each point found on a raster of triangle ids, then checked by
    its barycentric weights (a narrow tip's triangles are thinner than a raster cell: cap02q34's brim tip folded)."""
    from scipy.spatial import cKDTree
    ids = np.full((res + 1, res + 1), -1, np.int32)
    for t, tr in enumerate(tris):
        cv2.fillConvexPoly(ids, np.round(S[tr] * res).astype(np.int32), t)
    q = np.clip(np.round(Q * res).astype(int), 0, res)
    t = ids[q[:, 1], q[:, 0]]

    def bary(t, Q):
        a, b, c = S[tris[t, 0]], S[tris[t, 1]], S[tris[t, 2]]
        v0, v1, v2 = b - a, c - a, Q - a
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        den = np.where(np.abs(den) < 1e-15, 1e-15, den)
        w1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        w2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        return np.c_[1 - w1 - w2, w1, w2]

    t = np.where(t < 0, 0, t)
    W = bary(t, Q)
    bad = np.flatnonzero(W.min(1) < -1e-3)
    if len(bad):  # the right triangle among the nearest ones (else the least outside of them)
        cen = S[tris].mean(1)
        _, near = cKDTree(cen).query(Q[bad], k=min(24, len(tris)))
        for j, i in enumerate(bad):
            cand = np.atleast_1d(near[j])
            w = bary(cand, np.repeat(Q[i:i + 1], len(cand), 0))
            k = int(np.argmax(w.min(1)))
            t[i], W[i] = cand[k], np.clip(w[k], 0, None) / max(np.clip(w[k], 0, None).sum(), 1e-12)
    return (W[:, :, None] * X[tris[t]]).sum(1)


def _untangle(T: np.ndarray, tris: np.ndarray, photo: np.ndarray, fixed, rounds: int = 40) -> np.ndarray:
    """A fit's few triangles turned over (a coarse mesh by a narrow tip: the map sampled at its corners folds there)
    smoothed out: their inside corners moved to their neighbours' mean until none is turned (or `rounds` pass)."""
    T = T.copy()
    fx = np.zeros(len(T), bool)
    fx[np.asarray(fixed)] = True
    pu, pv = photo[tris[:, 1]] - photo[tris[:, 0]], photo[tris[:, 2]] - photo[tris[:, 0]]
    sp = np.sign(pu[:, 0] * pv[:, 1] - pu[:, 1] * pv[:, 0])
    e = np.unique(np.sort(np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], 1), axis=0)
    nb = [[] for _ in range(len(T))]
    for a, b in e:
        nb[a].append(b)
        nb[b].append(a)
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve
    for k in range(rounds):
        tu, tv = T[tris[:, 1]] - T[tris[:, 0]], T[tris[:, 2]] - T[tris[:, 0]]
        bad = (tu[:, 0] * tv[:, 1] - tu[:, 1] * tv[:, 0]) * sp <= 0
        if not bad.any():
            break
        vs = np.unique(tris[bad])
        # a few rings round them, solved as one uniform Tutte patch with the rest held: a map squeezed hard against
        # the outline (a square fit's far side) puts the first row past the boundary chords, and neighbour means
        # one at a time crept there too slowly (the synthetic brim kept 8 folds after 40 rounds)
        reg = set(vs.tolist())
        for _ in range(2 + k // 2):
            reg |= {n for v in list(reg) for n in nb[v]}
        free = np.array(sorted(v for v in reg if not fx[v]))
        if not len(free):
            break
        pos = {int(v): i for i, v in enumerate(free)}
        A = lil_matrix((len(free), len(free)))
        rhs = np.zeros((len(free), 2))
        for i, v in enumerate(free):
            A[i, i] = len(nb[v])
            for n in nb[v]:
                if n in pos:
                    A[i, pos[n]] -= 1
                else:
                    rhs[i] += T[n]
        A = A.tocsr()
        T[free] = np.c_[spsolve(A, rhs[:, 0]), spsolve(A, rhs[:, 1])]
    return T


def _simple_loop(loop: np.ndarray) -> np.ndarray:
    """A boundary loop that passes a vertex twice (a little flap joined to the mesh at one corner: cap02q34's brim
    tip) with the shorter way between the two visits cut out - the flap's vertices are then inside ones, placed by
    the solve, not pinned onto the template's outline (pinned, the flap folded over the brim's edge)."""
    loop = list(map(int, loop))
    while True:
        seen, cut = {}, None
        for i, v in enumerate(loop):
            if v in seen:
                a = seen[v]
                cut = (a, i) if i - a <= len(loop) - (i - a) else None
                if cut is None:  # the way round the end is the shorter one: keep the stretch between the visits
                    loop = loop[a:i]
                    break
                break
            seen[v] = i
        else:
            return np.asarray(loop)
        if cut is not None:
            loop = loop[:cut[0]] + loop[cut[1]:]


OCC_DEPTH = 0.03  # an outline stretch off the garment this deep (share of the piece's size) inside its hull: covered
OCC_MIN_PX = 8
OCC_SMOOTH = 0.04  # the smoothing along the outline: this share of its length (sigma)


def occluded_loop(xy: np.ndarray, labels: np.ndarray | None, own: int, r: int = 4) -> np.ndarray:
    """bool per point of a piece's outline loop (photo px): the edge there is something in front (fingers holding
    the brim), not the piece's own edge - off the garment (label 0, not another piece: a sewn edge) and dented into
    the piece's convex hull deeper than OCC_DEPTH of its size (the person: "chỗ ngón tay che đi mũ, lại kéo vào cho
    khớp là sai rồi": the template's rim was pinned round the thumb). The dent's shoulders go with it, while it is
    still a quarter that deep."""
    n = len(xy)
    if labels is None or n < 8:
        return np.zeros(n, bool)
    h, w = labels.shape[:2]
    off = np.zeros(n, bool)
    for i, (x, y) in enumerate(np.round(xy).astype(int)):
        win = labels[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)]
        other = win[(win != own) & (win > 0)]
        off[i] = (win == 0).any() and len(other) < 0.1 * win.size
    # the dent against the outline smoothed along its length (a brim's rim seen in perspective bends in gently: its
    # hull flagged the whole front edge of cap01..03; a finger is a sharp dent)
    seg = np.linalg.norm(np.roll(xy, -1, 0) - xy, axis=1)
    sig = max(OCC_SMOOTH * float(seg.sum()) / max(float(np.median(seg)), 1e-6), 2.0)
    k = np.arange(-int(3 * sig), int(3 * sig) + 1)
    wgt = np.exp(-k * k / (2 * sig * sig))
    wgt /= wgt.sum()
    S = np.stack([np.convolve(np.r_[xy[-len(k):, d], xy[:, d], xy[:len(k), d]], wgt, "same")[len(k):-len(k)]
                  for d in (0, 1)], 1)
    poly = xy.astype(np.float32).reshape(-1, 1, 2)
    depth = np.array([-cv2.pointPolygonTest(poly, (float(x), float(y)), True) for x, y in S])  # S outside: a dent
    thr = max(OCC_MIN_PX, OCC_DEPTH * float(max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]))))
    occ = off & (depth > thr)
    if not occ.any():
        return occ
    # out to its mouth: on along the outline while still off the garment and inside the piece's hull (a thumb across
    # the brim's tip: its top edge runs out wide to the brim's side, shallow against the smoothed outline - pinned,
    # the template's rim still ran round the thumb, cap03woman)
    hull = cv2.convexHull(xy.astype(np.float32))
    hd = np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), True) for x, y in xy])
    grow = off & ((depth > thr * 0.25) | (hd > OCC_MIN_PX))
    for _ in range(n):
        nxt = occ | (grow & (np.roll(occ, 1) | np.roll(occ, -1)))
        if (nxt == occ).all():
            break
        occ = nxt
    return occ


def occluded_area(mesh, labels: np.ndarray, own: int, shape) -> np.ndarray | None:
    """(H, W) bool: where something in front cuts into a piece's outline (fingers over a brim): each covered stretch
    of the outline (occluded_loop) closed by its chord and filled - the template's rim runs under it, out of sight,
    not to be measured against the fingers' edge."""
    lp = _simple_loop(_boundary_loop(mesh.tris()))
    xy = mesh.verts()[lp]
    occ = occluded_loop(xy, labels, own)
    if not occ.any():
        return None
    out = np.zeros(shape[:2], np.uint8)
    n = len(occ)
    start = int(np.flatnonzero(~occ)[0]) if (~occ).any() else 0
    run = []
    for i in range(n + 1):
        k = (start + i) % n
        if occ[k]:
            run.append(xy[k])
        elif run:
            # the dent and, off the garment, as far round it as it is long (the rim runs on out under the fingers)
            R = np.round(np.array(run)).astype(np.int32)
            one = np.zeros_like(out)
            cv2.fillPoly(one, [R], 1)
            cv2.polylines(one, [R], False, 1, 3)
            rad = int(max(20, OCC_REACH * max(np.ptp(R[:, 0]), np.ptp(R[:, 1]))))
            one = cv2.dilate(one, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)))
            out |= one & (labels[:out.shape[0], :out.shape[1]] == 0).astype(np.uint8)
            cv2.fillPoly(out, [R], 1)
            run = []
    return out.astype(bool)


OCC_REACH = 2.0  # how far round a covered stretch (x its size) the rim may run on under the fingers
OCC_RINGS = 3  # mesh rings round the covered outline whose template points are carried on from the cloth seen


def _carry_on(T: np.ndarray, tris: np.ndarray, photo: np.ndarray, occ_v: np.ndarray, rings: int = OCC_RINGS):
    """The fit by an outline stretch under fingers carried on smoothly from the rest (a thin-plate map photo ->
    template through the vertices away from it): left free there, the solve only averaged its neighbours and the
    cells by the thumb were squeezed into a pucker (cap03woman BR29 / BR38)."""
    from scipy.interpolate import RBFInterpolator
    if not len(occ_v):
        return T
    e = np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]
    near = np.zeros(len(T), bool)
    near[occ_v] = True
    for _ in range(rings):
        hit = near[e[:, 0]] | near[e[:, 1]]
        near[e[hit].ravel()] = True
    good = np.flatnonzero(~near)
    if len(good) < 12:
        return T
    sub = good[:: max(1, len(good) // 400)]
    sc = max(float(np.ptp(photo[:, 0])), float(np.ptp(photo[:, 1])), 1.0)
    f = RBFInterpolator(photo[sub] / sc, T[sub], kernel="thin_plate_spline", smoothing=1e-3)
    T = T.copy()
    T[near] = f(photo[near] / sc)
    return T


def _dart_shut(polygon, box):
    """(polygon, box, dart) with the outline's V dart sewn shut (dart None and the outline as it is when it has
    none)."""
    dt = dart_of(polygon)
    if dt is None:
        return polygon, box, None
    P = np.asarray(polygon, np.float64)
    n = len(P)
    notch = {(dt["ia"] + i) % n for i in range(1, (dt["ib"] - dt["ia"]) % n)}
    keep = [i for i in range(n) if i not in notch]
    # densified first: closing bends a straight edge round the apex (the hem: 38 px off when only its ends turned)
    dense = []
    for j, i in enumerate(keep):
        q = P[keep[(j + 1) % len(keep)]]
        m = max(1, int(np.hypot(*(q - P[i])) // 8))
        dense.append(P[i] + np.linspace(0, 1, m, endpoint=False)[:, None] * (q - P[i]))
    P = dart_close(np.vstack(dense), dt)
    lo, hi = P.min(0), P.max(0)
    return P, (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]), dt


def outline_harmonic_fit(polygon, box, mesh, dart: bool = False, dome: bool = False,
                         square: bool = False, labels: np.ndarray | None = None,
                         own: int | None = None) -> np.ndarray | None:
    """A piece whose whole outline shows (a pocket on the body): each mesh vertex's template point (canvas px). The
    boundary loop and the template's outline are split at their four box corners (top-left, top-right, bottom-right,
    bottom-left) and each side laid onto the other by arc length; the inside is a Tutte map (folds nowhere on a
    convex outline). None when the outline is unusable."""
    tris, photo = mesh.tris(), mesh.verts()
    loop = _simple_loop(_boundary_loop(tris))
    # a cap's front with a V dart: its sides are sewn together into the centre seam, so the photo's outline (a dome)
    # meets the template's outline with the notch closed (cap01front / cap02q34: the V laid on the dome's top, 13-21 px
    # off, 3-4% of the print squeezed). Fitted on the closed outline, then opened again
    polygon, box, dt = _dart_shut(polygon, box) if dart else (polygon, box, None)
    tl = _template_loop(polygon, box)
    if len(loop) < 8 or tl is None or len(tl) < 8:
        return None
    xy = photo[loop]
    area = lambda p: float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))  # noqa: E731
    if np.sign(area(xy)) != np.sign(area(tl)):
        tl = tl[::-1]
    cp, ct = _corner_idx(xy), _corner_idx(tl)
    # both loops start at their top-left corner
    xy_o, tl_o = np.roll(np.arange(len(xy)), -cp[0]), np.roll(np.arange(len(tl)), -ct[0])
    rp = {int(v): i for i, v in enumerate(xy_o)}
    rt = {int(v): i for i, v in enumerate(tl_o)}
    kp, kt = [rp[c] for c in cp] + [len(xy)], [rt[c] for c in ct] + [len(tl)]
    if kp != sorted(kp) or kt != sorted(kt):  # corners out of order round the loop: not a four-sided outline
        return None
    T = tl[tl_o]
    Tc = np.r_[T, T[:1]]
    tcum = np.r_[0, np.cumsum(np.hypot(*np.diff(Tc, axis=0).T))]
    X3 = brim_xyz(photo) if square and BRIM_CYL else photo  # lengths on the brim's curve (square: the brims)
    lp = loop[xy_o]
    # the outline under fingers in front: not pinned onto the template's rim (its length still counts: taken as the
    # chord across the dent, the whole map shifted and the lattice's far rows collapsed, cap03woman c14-16 r0-1)
    occ = occluded_loop(photo[lp], labels, own) if own is not None else np.zeros(len(lp), bool)
    seen = lp[~occ]
    pcum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[X3[lp], X3[lp][:1]], axis=0), axis=1))]
    target = np.zeros((len(xy), 2))
    tp = np.zeros(len(xy))  # each outline vertex's arc position on the template's outline
    for s in range(4):
        a, b = kp[s], kp[s + 1]
        fa, fb = tcum[kt[s]], tcum[kt[s + 1]]
        seg = pcum[a:b + 1]
        f = (seg[:-1] - seg[0]) / max(seg[-1] - seg[0], 1e-6)
        tp[a:b] = fa + f * (fb - fa)
    on_t = lambda q: np.c_[np.interp(q, tcum, Tc[:, 0]), np.interp(q, tcum, Tc[:, 1])]  # noqa: E731
    target = on_t(tp)
    if square:  # both sides onto one square, matched through it (corners to corners, each side by length)
        sq_p = np.zeros((len(photo), 2))
        sq_p[lp] = _loop_square(pcum, kp)
        # every outline point held on the square (freed, the whole square map shifted); the stretch under fingers
        # is carried on from the cloth seen afterwards (_carry_on)
        Sp = _tutte_w(tris, sq_p, lp, X3, "cot")
        # the raster outline's stair steps smoothed (each a little reflex corner a boundary triangle folds over),
        # the four corners kept
        Ts = T.copy()
        corner = np.zeros(len(T), bool)
        corner[[k % len(T) for k in kt[:4]]] = True
        for _ in range(3):
            avg = (np.roll(Ts, 1, 0) + Ts * 2 + np.roll(Ts, -1, 0)) / 4
            Ts = np.where(corner[:, None], Ts, avg)
        tcs = np.r_[0, np.cumsum(np.hypot(*np.diff(np.r_[Ts, Ts[:1]], axis=0).T))]
        step = max(float(np.ptp(T[:, 0])), float(np.ptp(T[:, 1]))) / 120
        V, ttri = _template_mesh(Ts, step)
        sq_t = np.zeros((len(V), 2))
        sq_t[:len(T)] = _loop_square(tcs, kt)
        St = _tutte_w(ttri, sq_t, np.arange(len(T)), V, "cot")
        out = _through_square(St, ttri, Sp, V)
        # the outline by arc length, side by side (looked up through the square, a far side's points came back out of
        # order: two boundary corners swapped turn their triangle over whatever the inside does)
        out[seen] = target[~occ]
        if occ.any():
            out = _carry_on(out, tris, photo, lp[occ])
            out[seen] = target[~occ]
        out = _untangle(out, tris, photo, seen)
        # a fold left on the outline itself (cap02q34's thin brim tip: three outline corners nearly in line, the
        # template's side bending the other way): those outline points slid along the template's outline to even
        # spacing, the four corners held, the inside untangled again
        at = np.full(len(photo), -1)
        at[lp] = np.arange(len(lp))
        hold = np.zeros(len(lp), bool)
        hold[kp[:4]] = True
        pu, pv = photo[tris[:, 1]] - photo[tris[:, 0]], photo[tris[:, 2]] - photo[tris[:, 0]]
        sp = np.sign(pu[:, 0] * pv[:, 1] - pu[:, 1] * pv[:, 0])
        for _ in range(12):
            tu, tv = out[tris[:, 1]] - out[tris[:, 0]], out[tris[:, 2]] - out[tris[:, 0]]
            bad = (tu[:, 0] * tv[:, 1] - tu[:, 1] * tv[:, 0]) * sp <= 0
            ks = at[np.unique(tris[bad])]
            ks = ks[ks >= 0]
            if not len(ks):
                break
            win = np.unique((ks[:, None] + np.arange(-3, 4)[None]) % len(lp))
            win = win[~hold[win]]
            ext = np.r_[tp, tcum[-1]]  # the loop's end meets its start (the top-left corner, held) at the full length
            prev, nxt = ext[win - 1], ext[win + 1]
            tp[win] = (prev + nxt) / 2 * 0.75 + tp[win] * 0.25
            out[seen] = on_t(tp)[~occ]
            out = _untangle(out, tris, photo, seen)
        return dart_close(out, dt, inverse=True) if dt is not None else out
    val = np.zeros((len(photo), 2))
    val[lp] = target
    T = _tutte_w(tris, val, seen, dome_xyz(photo), "cot") if dome else _tutte(tris, val, seen)
    if occ.any():
        T = _carry_on(T, tris, photo, lp[occ])
        T[seen] = target[~occ]
    return dart_close(T, dt, inverse=True) if dt is not None else T


RULED = True
RULED_PIECES = ("brim",)  # laid as a ruled strip between its two edges (the seam onto the crown, the rim)
RULED_N = 400  # samples along each edge
RULED_GAP = 0.06  # gaps in the seam run shorter than this share of the outline are closed
RULED_SMOOTH = 0.012  # the photo's edges smoothed along their length by this share of it (raster steps, the raster
# outline's 1-2 px stairs bent every row; the person: "cảm giác mọi thứ không hề mượt")


def _arc_resample(pts: np.ndarray, lens: np.ndarray | None, n: int) -> np.ndarray:
    """n points evenly along a polyline by arc length (lens: its segment lengths, e.g. 3D, else its own)."""
    pts = np.asarray(pts, np.float64)
    if lens is None:
        lens = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.r_[0, np.cumsum(lens)]
    q = np.linspace(0, cum[-1], n)
    return np.c_[np.interp(q, cum, pts[:, 0]), np.interp(q, cum, pts[:, 1])]


def _smooth_open(c: np.ndarray, sig: float) -> np.ndarray:
    """An open curve smoothed along its samples, its two ends held (reflected padding)."""
    if sig < 0.5:
        return c
    k = np.arange(-int(3 * sig), int(3 * sig) + 1)
    w = np.exp(-k * k / (2 * sig * sig))
    w /= w.sum()
    m = len(k) // 2
    out = []
    for d in (0, 1):
        x = c[:, d]
        # odd reflection about the ends: the end point stays, the curve's direction there too
        pad = np.r_[2 * x[0] - x[m:0:-1], x, 2 * x[-1] - x[-2:-m - 2:-1]]
        out.append(np.convolve(pad, w, "valid"))
    return np.stack(out, 1)


def _longest_run(flag: np.ndarray) -> tuple[int, int] | None:
    """(start, end exclusive) of the longest circular run of True, indices may pass the end (mod n)."""
    n = len(flag)
    if not flag.any():
        return None
    if flag.all():
        return 0, n
    s0 = int(np.flatnonzero(~flag)[0])
    best, cur = None, None
    for j in range(1, n + 1):
        i = (s0 + j) % n
        if flag[i]:
            cur = (s0 + j, s0 + j + 1) if cur is None else (cur[0], s0 + j + 1)
            if best is None or cur[1] - cur[0] > best[1] - best[0]:
                best = cur
        else:
            cur = None
    return best


def _ruled_solve(pts: np.ndarray, Pi, Po, Ti, To) -> np.ndarray:
    """Photo points -> template points through two ruled strips sampled alike: photo edges Pi, Po and template
    edges Ti, To (N samples each, start to end alike); a point's (s, t) on the photo's strip, then the template's."""
    from scipy.interpolate import griddata
    N, M = len(Pi), 64
    t = np.linspace(0, 1, M)[None, :, None]
    Q = (1 - t) * Pi[:, None] + t * Po[:, None]
    ss, tt = np.meshgrid(np.linspace(0, 1, N), np.linspace(0, 1, M), indexing="ij")
    st = griddata(Q.reshape(-1, 2), np.c_[ss.ravel(), tt.ravel()], pts, method="linear")
    bad = ~np.isfinite(st).all(1)
    if bad.any():
        st[bad] = griddata(Q.reshape(-1, 2), np.c_[ss.ravel(), tt.ravel()], pts[bad], method="nearest")
    s_, t_ = np.clip(st[:, 0], 0, 1), np.clip(st[:, 1], 0, 1)
    si = s_ * (N - 1)
    ti_ = lambda C: np.c_[np.interp(si, np.arange(N), C[:, 0]), np.interp(si, np.arange(N), C[:, 1])]  # noqa: E731
    return (1 - t_)[:, None] * ti_(Ti) + t_[:, None] * ti_(To)


def _seam_run(xy: np.ndarray, labels: np.ndarray, seam: int) -> tuple[int, int] | None:
    """The outline's longest run along label `seam` (short gaps closed), (start, end exclusive) mod len(xy)."""
    h, w = labels.shape[:2]
    r = 4
    near = np.zeros(len(xy), bool)
    for i, (x, y) in enumerate(np.round(xy).astype(int)):
        win = labels[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)]
        near[i] = (win == seam).any()
    # short gaps closed (the seam's px a little off the raster outline, a stitch's shadow): the longest run alone
    # took a third of the seam and laid the brim's middle on the template's side
    gap = max(3, int(RULED_GAP * len(xy)))
    if near.any() and not near.all():
        on = np.flatnonzero(near)
        d = (np.roll(on, -1) - on) % len(xy)
        for i0, dd in zip(on, d):
            if 1 < dd <= gap:
                near[(i0 + np.arange(1, dd)) % len(xy)] = True
    run = _longest_run(near)
    if run is None or run[1] - run[0] < 8 or run[1] - run[0] > len(xy) - 8:
        return None
    return run


ARC_PIECES = ("brim",)  # laid as a rigid bent plate (brim_project) posed onto the photo piece
ARC_MIN_IOU = 0.93  # under this the posed plate is not that brim: the ruled fit instead
# the plate's bounds: its bend (radius / template width) is the brim's own shape, about the same on every photo
# (front views 0.42-0.64); the pose: yaw, pitch (the brim tipped down), roll, scale, x, y, perspective
BRIM_RHO = (0.35, 0.75)
BRIM_PITCH = (-1.2, 0.2)
BRIM_PERSP = (-0.35, 0.35)
_ARC_MEMO: dict = {}


def brim_project(p, U, V, bw: float, bh: float):
    """A cap brim as a RIGID plate (the person, 2026-12-09: "cơ bản là nó cứng"): the flat template (U across, V
    from the crown seam out to the rim, box fractions) bent round an axis running front-back with radius rho x its
    width (no stretch), then posed: yaw, pitch, roll, scale s, position (tx, ty) and a weak perspective k. Photo px.
    Its front view is the person's own hand-tuned brim (cap10table): straight columns narrowing to the sides
    (x = R sin(X / R)), rows one curve shifted down; a turned cap is the same plate turned, not a new warp."""
    rho, yaw, pitch, roll, sc, tx, ty, k = p
    X = (np.asarray(U, float) - 0.5) * bw
    Z = np.asarray(V, float) * bh
    R = rho * bw
    P = np.stack([R * np.sin(X / R), R * (1 - np.cos(X / R)), Z], -1)
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    rot = (np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
           @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]))
    Q = P @ rot.T
    f = 1 / (1 + k * Q[..., 2] / bw)
    return np.stack([tx + sc * Q[..., 0] * f, ty + sc * Q[..., 1] * f], -1)


def arc_params(polygon, box, labels: np.ndarray, own: int):
    """The brim plate's pose fitted to the photo piece (labels == own): the template outline projected onto it,
    1 - IoU minimised (differential evolution at 1/4 size, two seeds, then Nelder-Mead at 1/2), plus a smooth
    pull of its edge onto the piece's (_arc_edge_fix). (warp, iou) or None."""
    from scipy.optimize import differential_evolution, minimize
    m = labels == own
    if m.sum() < 500:
        return None
    key = (hash(m.tobytes()), json.dumps(np.asarray(polygon, float).round(2).tolist()), tuple(box))
    if key in _ARC_MEMO:
        return _ARC_MEMO[key]
    bx, by, bw, bh = box
    P = np.asarray(polygon, float)
    U, V = (P[:, 0] - bx) / bw, (P[:, 1] - by) / bh
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = max(1, x1 - x0), max(1, y1 - y0)

    def cost_at(sc):
        M = cv2.resize(m.astype(np.uint8), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) > 0

        def cost(p):
            q = brim_project(p, U, V, bw, bh) * sc
            if not np.isfinite(q).all() or np.abs(q).max() > 1e5:
                return 1.0
            r = np.zeros(M.shape, np.uint8)
            cv2.fillPoly(r, [np.rint(q * 4).astype(np.int32)], 1, shift=2)
            r = r > 0
            return 1 - (r & M).sum() / max(1, (r | M).sum())
        return cost
    s0 = w / bw
    bounds = [BRIM_RHO, (-1.45, 1.45), BRIM_PITCH, (-0.7, 0.7), (0.3 * s0, 3 * s0), (x0 - w, x1 + w),
              (y0 - 2 * h, y1 + h), BRIM_PERSP]
    best = None
    for seed in (1, 2):
        r = differential_evolution(cost_at(0.25), bounds, popsize=30, maxiter=300, tol=1e-7, seed=seed, polish=False)
        if best is None or r.fun < best.fun:
            best = r
    r = minimize(cost_at(0.5), best.x, method="Nelder-Mead", options={"maxiter": 5000})
    prm = np.asarray(r.x, float)
    fwd0 = lambda uu, vv: brim_project(prm, uu, vv, bw, bh)  # noqa: E731
    out = (_ArcWarp(fwd0, _arc_edge_fix(fwd0, U, V, m)), float(1 - r.fun))
    out[0].p = prm
    _ARC_MEMO[key] = out
    return out


ARC_FIX_MAX = 40.0  # px: the outline pulled onto the piece's edge by at most this (beyond: an occluder, left)
ARC_FIX_SMOOTH = 0.3  # thin-plate smoothing of that pull, in box fractions^2 x n


def _arc_edge_fix(fwd0, U, V, m):
    """The template outline on the posed plate is a few px off the piece's edge: the pull of each outline point onto
    the nearest edge px, as a smooth thin-plate field over the box fractions, so the edge lands on the seam and the
    rows inside keep the plate's shape (the person bent the top rows the same way). None when no edge."""
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import cKDTree
    n = len(U)
    k = np.linspace(0, n, max(4 * n, 400), endpoint=False)
    i = k.astype(int) % n
    f = k - np.floor(k)
    j = (i + 1) % n
    uu, vv = U[i] * (1 - f) + U[j] * f, V[i] * (1 - f) + V[j] * f
    q = fwd0(uu, vv)
    edge = (m ^ cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
    ey, ex = np.nonzero(edge)
    if len(ex) < 20:
        return None
    d, idx = cKDTree(np.c_[ex, ey]).query(q)
    r = np.c_[ex[idx], ey[idx]] - q
    ok = d <= ARC_FIX_MAX
    if ok.sum() < 20:
        return None
    st = np.c_[uu, vv][ok]
    return RBFInterpolator(st, r[ok], kernel="thin_plate_spline", smoothing=ARC_FIX_SMOOTH * len(st) * 1e-4)


class _ArcWarp:
    """The posed plate plus its edge pull: fwd(U, V) -> photo px, inv(xy) -> box fractions (numerically: a dense
    forward lattice read backwards, then a fixed point through the pull)."""
    INV_N = 160

    def __init__(self, fwd0, fix=None):
        self.fwd0, self.fix, self._back = fwd0, fix, None

    def fwd(self, U, V):
        q = self.fwd0(U, V)
        if self.fix is not None:
            q = q + self.fix(np.c_[np.ravel(U), np.ravel(V)]).reshape(q.shape)
        return q

    def _inv0(self, xy):
        if self._back is None:
            from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
            g = np.linspace(-0.25, 1.25, self.INV_N)  # past the plate too (nodes off the piece); a turned view folds there (ARC_YAW_MAX)
            uu, vv = (a.ravel() for a in np.meshgrid(g, g))
            q = self.fwd0(uu, vv)
            self._back = (LinearNDInterpolator(q, np.c_[uu, vv]), NearestNDInterpolator(q, np.c_[uu, vv]))
        out = self._back[0](xy)
        bad = ~np.isfinite(out).all(1)
        if bad.any():
            out[bad] = self._back[1](xy[bad])
        return out

    def inv(self, xy):
        xy = np.asarray(xy, float)
        uv = self._inv0(xy)
        if self.fix is not None:
            for _ in range(8):  # fixed point: xy = plate(uv) + pull(uv)
                uv = self._inv0(xy - self.fix(uv))
        return uv


def arc_of(polygon, box, piece: str, labels):
    """The posed brim plate for a piece that takes it (ARC_PIECES, fitted well), else None."""
    if labels is None or _base(piece) not in ARC_PIECES:
        return None
    from fullprint.layers import NAMES
    got = arc_params(polygon, box, labels, NAMES.index(_base(piece)) + 1)
    return got[0] if _arc_ok(got) else None


ARC_YAW_MAX = 0.35  # rad: a cap turned further keeps the ruled fit for now (cap09side, a profile: the plate posed
# 90 degrees off, the print running along the brim; cap08 3/4: specks at the near tip), 2026-12-09


def _arc_ok(got) -> bool:
    return got is not None and got[1] >= ARC_MIN_IOU and abs(float(got[0].p[1])) <= ARC_YAW_MAX


def arc_fit(polygon, box, mesh, labels: np.ndarray, own: int) -> np.ndarray | None:
    """Each mesh vertex's template point by the posed plate (arc_params), None when it does not fit."""
    got = arc_params(polygon, box, labels, own)
    if not _arc_ok(got):
        return None
    bx, by, bw, bh = box
    return got[0].inv(mesh.verts()) * (bw, bh) + (bx, by)


def ruled_fit(polygon, box, mesh, labels: np.ndarray, own: int, seam: int) -> np.ndarray | None:
    """A cap's brim (a U strip: its inner edge sewn onto the crown, its outer edge the rim) as a ruled strip: each
    edge laid onto the template's by arc length (the photo's on the brim's cylinder, brim_xyz: the sides turn away),
    the point at t across the strip between the two edges' points at s (the same in the template). Smooth by
    construction: rows follow the two edges, columns are straight rulings - the Tutte maps through a square bent
    every row where the square's corners sat on the rim (the person: "cảm giác mọi thứ không hề mượt"). The rim
    under fingers is bridged (occluded_loop), not followed. None when the edges cannot be found."""
    from scipy.interpolate import griddata
    tris, photo = mesh.tris(), mesh.verts()
    loop = _simple_loop(_boundary_loop(tris))
    tl = _template_loop(polygon, box)
    if len(loop) < 16 or tl is None or len(tl) < 16:
        return None
    xy = photo[loop]
    area = lambda p: float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))  # noqa: E731
    if np.sign(area(xy)) != np.sign(area(tl)):
        tl = tl[::-1]
    run = _seam_run(xy, labels, seam)
    if run is None:
        return None
    n = len(xy)
    idx = np.arange(run[0], run[1]) % n
    inner_p = xy[idx]
    rest = np.arange(run[1], run[0] + n + 1) % n  # from the seam's end round to its start
    occ = occluded_loop(xy, labels, own)
    # the template's seam: the U notch between the two short tip edges along the box's top
    ct = _corner_idx(tl)
    a, b = ct[0], ct[1]
    nt = len(tl)
    top = np.arange(a, a + ((b - a) % nt) + 1) % nt  # top-left to top-right the way round the top (the notch)
    if len(top) > nt * 0.8:
        return None
    ymin, hh = float(tl[:, 1].min()), float(np.ptp(tl[:, 1]))
    flat = tl[top, 1] - ymin < 0.01 * hh
    k0 = int(np.argmax(~flat))
    k1 = len(top) - int(np.argmax(~flat[::-1]))
    if k1 - k0 < 8:
        return None
    inner_t = tl[top[k0 - 1 if k0 else 0:k1 + 1]]
    outer_t = tl[np.r_[np.arange(b, b + ((a - b) % nt) + 1) % nt]]  # top-right round the outside to top-left
    # the photo's seam runs start -> end in the loop's direction; the template's notch too (same orientation), but
    # which of its ends is the seam's start: the one nearer the photo seam's start in box fractions
    def frac(p, ref):
        lo, hi = ref.min(0), ref.max(0)
        return (p - lo) / np.maximum(hi - lo, 1e-6)
    if np.linalg.norm(frac(inner_p[0], xy) - frac(inner_t[0], tl)) > np.linalg.norm(frac(inner_p[0], xy) - frac(inner_t[-1], tl)):
        return None  # orientations disagree: leave it to the square fit
    N = RULED_N
    # photo edges: the seam start -> end; the rim from the seam's start round to its end (reversed `rest`)
    out_idx = rest[::-1]
    keep = ~occ[out_idx]
    keep[0] = keep[-1] = True
    oi = out_idx[keep]
    sig = RULED_SMOOTH * N * 2  # samples

    X3 = brim_xyz(photo)[loop]  # lengths on the brim's cylinder (its sides turn away)
    seg3 = lambda ids: np.linalg.norm(np.diff(X3[ids], axis=0), axis=1)  # noqa: E731
    Pi = _smooth_open(_arc_resample(xy[idx], seg3(idx), N), sig)
    Po = _smooth_open(_arc_resample(xy[oi], seg3(oi), N), sig)
    Ti = _arc_resample(inner_t, None, N)
    To = _arc_resample(outer_t[::-1], None, N)  # top-left round the outside to top-right
    return _ruled_solve(photo, Pi, Po, Ti, To)
    return T


def _tutte(tris: np.ndarray, val: np.ndarray, fixed_idx: np.ndarray) -> np.ndarray:
    """The inside vertices solved as a uniform-weight (Tutte) harmonic map of the fixed ones (mean-value weights
    from the photo's triangles were tried: no better, 9129's tee sleeve worse)."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    n = len(val)
    is_fixed = np.zeros(n, bool)
    is_fixed[fixed_idx] = True
    val = val.copy()
    e = np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]
    e = np.unique(np.sort(e, 1), axis=0)
    i, j = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    W = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    deg = np.asarray(W.sum(1)).ravel()
    free = ~is_fixed
    if free.sum() == 0:
        return val
    Lm = (diags(deg) - W).tocsr()
    A = Lm[free][:, free]
    rhs = -Lm[free][:, is_fixed] @ val[is_fixed]
    sol = np.stack([spsolve(A.tocsc(), rhs[:, d]) for d in (0, 1)], 1)
    val[free] = sol
    return val


def _tutte_w(tris: np.ndarray, val: np.ndarray, fixed_idx: np.ndarray, photo: np.ndarray, kind: str = "mvc") -> np.ndarray:
    """The inside vertices as a harmonic map with weights from the photo's triangles: mean-value ("mvc") or
    cotangent ("cot", clipped >= 0). A small triangle by the neckline then gets a small part of the template, so a
    dense boundary does not soak up the squeeze the uniform weights give it."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    n = len(val)
    P = np.asarray(photo, np.float64)
    I, J, Wt = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        i, j, k = tris[:, a], tris[:, b], tris[:, c]
        u, v = P[j] - P[i], P[k] - P[i]
        lu, lv = np.linalg.norm(u, axis=1) + 1e-9, np.linalg.norm(v, axis=1) + 1e-9  # 2D or 3D (a dome)
        cosA = np.clip((u * v).sum(1) / (lu * lv), -1, 1)
        A = np.arccos(cosA)  # the angle at i
        if kind == "mvc":
            t = np.tan(A / 2)
            I += [i, i]; J += [j, k]; Wt += [t / lu, t / lv]
        else:
            # cot of the angle at i weighs the opposite edge j-k
            cot = cosA / np.maximum(np.sin(A), 1e-6)
            cot = np.maximum(cot, 0.0) + 1e-3
            I += [j, k]; J += [k, j]; Wt += [cot / 2, cot / 2]
    W = coo_matrix((np.concatenate(Wt), (np.concatenate(I), np.concatenate(J))), shape=(n, n)).tocsr()
    is_fixed = np.zeros(n, bool)
    is_fixed[fixed_idx] = True
    val = val.copy()
    free = ~is_fixed
    if free.sum() == 0:
        return val
    from scipy.sparse import diags
    Lm = (diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()
    A_ = Lm[free][:, free]
    rhs = -Lm[free][:, is_fixed] @ val[is_fixed]
    val[free] = np.stack([spsolve(A_.tocsc(), rhs[:, d]) for d in (0, 1)], 1)
    return val


BEND_SMOOTH = 40  # the thin-plate through the labels: a little slack (a label read a few px off does not ripple)


def bend_fit(T: np.ndarray, mesh, bend, edge_px: float = 30.0, outline=None, keep_trend: bool = False,
             free=None) -> np.ndarray:
    """The fit T (each mesh vertex's canvas px) bent so each label sits where it was read on the reference: bend =
    [(template point canvas px, photo px)]. The moves (photo px: read place - where the fit puts the label now) are
    carried over the piece by a thin-plate map and fade to none within `edge_px` of the piece's photo edge, so the
    seams stay where the fit measured them; each vertex then takes the fit's template point at (its place - move)."""
    from scipy.interpolate import RBFInterpolator
    tris, photo = mesh.tris(), mesh.verts()
    S = np.array([b[0] for b in bend], np.float64)
    Q = np.array([b[1] for b in bend], np.float64)
    k, bary = _locate(T, tris, S)
    inside = bary.min(1) > -0.05
    if inside.sum() < 3:
        return T
    P = (bary[..., None] * photo[tris[k]]).sum(1)
    S, Q, P = S[inside], Q[inside], P[inside]
    if BEND_TREND == "affine" and len(Q) >= 6 and not keep_trend:
        # the image model does not keep the garment's geometry (b9b8: its body ~80 px shorter): the overall shift /
        # squeeze / tilt between the reference and the photo is left out, only the rows' own bending is taken
        Qh = np.c_[Q, np.ones(len(Q))]
        A, *_ = np.linalg.lstsq(Qh, P, rcond=None)
        Q = Qh @ A
    d = Q - P
    # the piece's edge holds still (zero moves along it): the bend dies out smoothly between the labels and the
    # seams, instead of the plane's trend running on to the edge and being squeezed there
    loop = _boundary_loop(tris)
    seam = np.ones(len(loop), bool)
    if outline is not None and len(outline) > 2:
        # only the edge that lies on the template's outline is a seam; an edge inside it is where something in front
        # (an arm across the body) covers the piece: that one is free, else the rows next to the arm were squeezed
        ol = np.asarray(outline, np.float64)
        seg = np.r_[ol, ol[:1]]
        dense = np.concatenate([np.linspace(seg[i], seg[i + 1], 8, endpoint=False) for i in range(len(ol))])
        from scipy.spatial import cKDTree
        tol = 0.03 * float(np.ptp(ol, 0).max())
        seam = cKDTree(dense).query(T[loop])[0] < tol
        if seam.sum() < 3:
            seam[:] = True
    if free is not None:
        # an edge along something lying over the piece (a hoodie front's edge under the hood: the neckline is inside
        # the hood) is no seam either: the bend moves it as the labels say
        seam &= ~np.asarray(free, bool)[loop]
        if seam.sum() < 3:
            seam[:] = True
    sl = loop[seam]
    edge = photo[sl[:: max(1, len(sl) // 120)]]
    far = np.min(np.hypot(*(edge[:, None] - Q[None]).transpose(2, 0, 1)), 1) > 0.5 * edge_px
    edge = edge[far]
    f = RBFInterpolator(np.r_[Q, edge], np.r_[d, np.zeros_like(edge)], kernel="thin_plate_spline",
                        smoothing=BEND_SMOOTH, degree=1)
    mv = f(photo)
    # and fade by the distance to the mesh's outline (the piece's photo edge)
    x0, y0 = np.floor(photo.min(0)).astype(int) - 2
    x1, y1 = np.ceil(photo.max(0)).astype(int) + 2
    m = np.ones((y1 - y0, x1 - x0), np.uint8)
    pts = np.rint(photo[loop] - (x0, y0)).astype(np.int32)
    for i in np.flatnonzero(seam & np.roll(seam, -1)):  # distance to the seams only
        cv2.line(m, tuple(map(int, pts[i])), tuple(map(int, pts[(i + 1) % len(pts)])), 0, 1)
    if m.all():
        m[tuple(pts[seam][:, ::-1].T)] = 0
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    xi = np.clip(np.rint(photo[:, 0] - x0).astype(int), 0, m.shape[1] - 1)
    yi = np.clip(np.rint(photo[:, 1] - y0).astype(int), 0, m.shape[0] - 1)
    fade = np.clip(dist[yi, xi] / max(edge_px, 1e-6), 0, 1)
    fade = fade * fade * (3 - 2 * fade)  # smooth step
    fade[sl] = 0.0  # the seams themselves never move
    mv = mv * fade[:, None]

    def signed(V):
        a, b, c = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
        return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    from scipy.sparse import coo_matrix
    nv = len(photo)
    ii = np.r_[tris[:, 0], tris[:, 1], tris[:, 2], tris[:, 1], tris[:, 2], tris[:, 0]]
    jj = np.r_[tris[:, 1], tris[:, 2], tris[:, 0], tris[:, 0], tris[:, 1], tris[:, 2]]
    A = coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(nv, nv)).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)

    def smooth(v, n=3):
        for _ in range(n):
            v = 0.5 * v + 0.5 * (A @ v) / deg[:, None]
        return v * fade[:, None] if fade is not None else v
    out = T
    aT = signed(T) * np.sign(np.median(signed(T)))
    okT = aT > 0.1 * np.median(np.abs(aT))  # triangles the fit itself already squeezes / folds are not ours to fix
    last = []
    for _ in range(40):  # no fold: where the bent map turns a triangle over (or squeezes it to < 1/4), move less
        k2, b2 = _locate(photo, tris, photo - mv)
        out = (b2[..., None] * T[tris[k2]]).sum(1)
        out[fade <= 0] = T[fade <= 0]
        ar = signed(out) * np.sign(np.median(signed(T)))
        bad = (ar < 0.1 * np.abs(signed(T))) & okT
        last.append(int(bad.sum()))
        if not bad.any() or (len(last) > 4 and min(last[-4:]) >= min(last[:-4]) and last[-1] <= 2):
            break
        vb = np.unique(tris[bad])
        w = np.ones(len(photo))
        w[vb] = 0.7
        mv = mv * w[:, None]
        # spread the easing a little so the next round does not fold the ring around
        nb = np.unique(tris[np.isin(tris, vb).any(1)])
        mv[nb] *= 0.9
        mv = smooth(mv, 1)
    return out


BEND_TREND = "affine"  # "affine": only the bending beyond an affine map of the reference onto the fit | "none"
BEND_MODE = "warp"  # "warp": bend_fit (moves faded to the edge, eased where they would fold) | "solve": labels pin
# vertices in the harmonic solve (tried on b9b8 F: spikes round each pinned vertex, 73 vs 90)


def bend_solve(T: np.ndarray, mesh, bend, near_px: float = 25.0) -> np.ndarray:
    """The fit re-solved with the labels read on the reference as extra pins: its boundary keeps the fit's points
    (the seams), the mesh vertex nearest each label's read place takes the label's template point (moved by the
    fit's local slope for the few px between them), the rest is harmonic again - smooth, the rows run through the
    labels."""
    tris, photo = mesh.tris(), mesh.verts()
    loop = _boundary_loop(tris)
    val = T.copy()
    fixed = list(loop)
    used = set(loop.tolist())
    for S, Q in bend:
        S, Q = np.asarray(S, np.float64), np.asarray(Q, np.float64)
        dd = np.hypot(*(photo - Q).T)
        v = int(np.argmin(dd))
        if dd[v] > near_px or v in used:
            continue
        # the fit's slope at v (template px per photo px) carries S over the gap v - Q
        nb = np.unique(tris[(tris == v).any(1)])
        nb = nb[nb != v]
        if len(nb) >= 2:
            J, *_ = np.linalg.lstsq(photo[nb] - photo[v], T[nb] - T[v], rcond=None)
            val[v] = S + (photo[v] - Q) @ J
        else:
            val[v] = S
        fixed.append(v)
        used.add(v)
    return _tutte(tris, val, np.asarray(fixed))


def _bend_parts(bend):
    """bend as kept: [(template px, photo px)] or {points, keep_trend} -> (points, keep_trend)."""
    if isinstance(bend, dict):
        return bend.get("points") or [], bool(bend.get("keep_trend"))
    return bend or [], False


BEND_FREE_OVER = ("hood",)  # a body's edge next to these lies under them: free in a bend


def _bend_free(mesh, piece: str, labels, r: int = 6):
    """Per mesh vertex: on the body's edge next to a piece lying over it (BEND_FREE_OVER), within r px."""
    if labels is None or _base(piece) != "F":
        return None
    from fullprint.layers import NAMES
    lab = np.asarray(labels)
    over = np.isin(lab, [NAMES.index(k) + 1 for k in BEND_FREE_OVER])
    if not over.any():
        return None
    near = cv2.dilate(over.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)
    v = np.rint(mesh.verts()).astype(int)
    h, w = lab.shape
    return near[np.clip(v[:, 1], 0, h - 1), np.clip(v[:, 0], 0, w - 1)]


def _bend(T, mesh, bend, piece, polygon, box, vis, labels):
    pts, keep = _bend_parts(bend)
    if not pts:
        return T
    if BEND_MODE == "solve":
        return bend_solve(T, mesh, pts)
    ol = np.asarray(polygon, np.float64) if piece in ("F", "B") else visible_outline(polygon, box, vis)
    # with the reference's own placement kept, a front's edge along the hood moves too (the neckline is inside it)
    return bend_fit(T, mesh, pts, outline=ol, keep_trend=keep, free=_bend_free(mesh, piece, labels) if keep else None)


def harmonic_map(polygon, box, mesh, piece: str, grid: int = 128, vis=None, labels=None, bend=None):
    """harmonic_fit as a design map over the piece's uv lattice: (grid, grid, 2) canvas px (as fit_map). `bend`:
    labels read on the reference [(template canvas px, photo px)] (bend_fit)."""
    T = harmonic_fit(polygon, box, mesh, piece, vis, labels=labels)
    if T is None:
        return None
    if bend:
        T = _bend(T, mesh, bend, piece, polygon, box, vis, labels)
    uv, tris = mesh.uvs(), mesh.tris()
    lo, hi = uv.min(0), uv.max(0)
    g = np.linspace(0, 1, grid)
    qq = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) * (hi - lo) + lo
    k, bary = _locate(uv, tris, qq)
    lin = (bary[..., None] * T[tris[k]]).sum(1)
    arc = None if bend else arc_of(polygon, box, piece, labels)
    if arc is not None:  # the formula itself at each lattice point's photo px: no kink at the mesh's triangles
        bx, by, bw, bh = box
        lin = arc.inv((bary[..., None] * mesh.verts()[tris[k]]).sum(1)) * (bw, bh) + (bx, by)
    elif _base(piece) in SMOOTH_MAP_PIECES:
        lin = _smooth_between(T, uv, qq, lin, dart_of(polygon) if _base(piece) in DART_PIECES else None)
    return lin.reshape(grid, grid, 2)


SMOOTH_MAP_PIECES = ("crown",)  # the fit between mesh vertices C1-smooth (Clough-Tocher), not
# linear per triangle: the cap's mesh is coarse (~44 px edges) and every printed line bent at each triangle's edge
# (the person: "cảm giác mọi thứ không hề mượt")


def _smooth_between(T: np.ndarray, uv: np.ndarray, qq: np.ndarray, lin: np.ndarray, dart: dict | None) -> np.ndarray:
    """The mesh's template points at uv lattice points qq, interpolated C1-smooth through the vertices (the dart
    sewn shut first: the map jumps across its seam). `lin` (the linear values) where the smooth one has none."""
    from scipy.interpolate import CloughTocher2DInterpolator
    V = dart_close(T, dart) if dart is not None else T
    try:
        out = CloughTocher2DInterpolator(uv, V)(qq)
    except Exception:
        return lin
    ok = np.isfinite(out).all(1)
    if dart is not None:
        out[ok] = dart_close(out[ok], dart, inverse=True)
    out[~ok] = lin[~ok]
    return out


GRID_FLAT = 0.02  # a fit triangle under this share of the median template / photo area ratio (or flipped) is squashed


def squashed_tris(T: np.ndarray, photo: np.ndarray, tris: np.ndarray, flat: float = GRID_FLAT) -> np.ndarray:
    """Per mesh triangle: the fit (photo -> template T) squashed it flat or flipped it - its template area under
    `flat` x the median template / photo area ratio, or turned the other way round."""
    tu, tv = T[tris[:, 1]] - T[tris[:, 0]], T[tris[:, 2]] - T[tris[:, 0]]
    pu, pv = photo[tris[:, 1]] - photo[tris[:, 0]], photo[tris[:, 2]] - photo[tris[:, 0]]
    ta = tu[:, 0] * tv[:, 1] - tu[:, 1] * tv[:, 0]
    pa = pu[:, 0] * pv[:, 1] - pu[:, 1] * pv[:, 0]
    r = ta / np.where(np.abs(pa) > 1e-9, pa, 1e-9)
    med = float(np.median(r))
    return (r * np.sign(med) < flat * abs(med)) | (np.abs(pa) <= 1e-9)


def harmonic_grid(polygon, box, mesh, piece: str, cols: int, rows: int, vis=None, labels=None,
                  bend=None) -> np.ndarray | None:
    """The harmonic fit as a step-3 grid: (n, 2) photo px of each template lattice node. `bend` as harmonic_map, so
    step 3's editor shows the same fit the render uses."""
    T = harmonic_fit(polygon, box, mesh, piece, vis, labels=labels)
    if T is None:
        return None
    if bend:
        T = _bend(T, mesh, bend, piece, polygon, box, vis, labels)
    bx, by, bw, bh = box
    arc = None if bend else arc_of(polygon, box, piece, labels)
    if arc is not None:  # the nodes straight from the formula (harmonic_map uses its inverse)
        g = grid_st(cols, rows)
        return arc.fwd(g[:, 0], g[:, 1])
    st = lattice_open(grid_st(cols, rows), dart_box(polygon, box) if _base(piece) in DART_PIECES else None)
    st = st * (bw, bh) + (bx, by)
    tris, photo = mesh.tris(), mesh.verts()
    k, bary = _locate(T, tris, st)
    out = (bary[..., None] * photo[tris[k]]).sum(1)
    outside = bary.min(1) < -1e-6
    # a node "inside" a triangle the fit squashed flat or flipped (a hem corner pinned onto one template point): its
    # photo point is that triangle's speck, and every node past the seam there landed on it - the lattice fanned
    # into one point (gen0011 F: 37 nodes of the right column on one hem corner px). Carried on as off the piece
    bad = squashed_tris(T, photo, tris)
    outside |= bad[k]
    if outside.any():
        # a node off the mapped piece (the box's corners past the seam, under a covering arm): the nearest
        # triangle's affine carried on threw such nodes about and the saved lattice folded at the edge (b9b8 F 90 ->
        # 54); a smooth thin-plate map through the mesh carries the fit on instead
        good = np.setdiff1d(np.arange(len(T)), np.unique(tris[bad]))
        from scipy.interpolate import RBFInterpolator
        loop = _boundary_loop(tris)
        sub = np.unique(np.r_[np.arange(0, len(T), max(1, len(T) // 300)), loop])
        sub = np.intersect1d(sub, good) if len(np.intersect1d(sub, good)) >= 10 else sub
        f = RBFInterpolator(T[sub], photo[sub], kernel="thin_plate_spline", smoothing=1.0)
        out[outside] = f(st[outside])
    return out


def fit_maps(spec: dict, layers, pieces_crops: dict, labels=None, bends=None, context=None) -> dict:
    """{piece: fit_map} for the template's body pieces and sleeves (the ribs, hood, pocket keep their box).
    `context`: all the template's layers when `layers` is only some of them - a sleeve's visible half depends on
    which body pieces the photo shows (a back view), and fitted from `[layer]` alone it took the front's half."""
    from fullprint.template import TriMesh

    out = {}
    all_layers = layers if context is None else context
    for layer in layers:
        p = layer.piece
        if p not in FIT_PIECES or p not in pieces_crops or not isinstance(layer.mesh, TriMesh):
            continue
        part = spec["pieces"].get(FIT_PART[p])
        if not part or not part.get("polygon"):
            continue
        if p in HARMONIC:
            m = harmonic_map(part["polygon"], pieces_crops[p], layer.mesh, p, vis=visible_span(p, layer, all_layers),
                             labels=labels, bend=(bends or {}).get(p))
        else:
            m = fit_map(part["polygon"], pieces_crops[p], layer.mesh.uvs(), layer.mesh.tris(), p,
                        vis=visible_span(p, layer, all_layers))
        if m is not None:
            out[p] = m
    return out
