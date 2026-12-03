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
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fullprint.psd import Psd

KIND_NAMES = {"tee": "Áo phông (T-shirt 3D)", "sweat": "Áo nỉ (Sweater 3D)", "hoodie": "Hoodie 3D"}
PARTS = ("front", "back", "lsleeve", "rsleeve", "hood", "pocket")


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


def guess_kind(pieces: list[str]) -> str:
    """The print template a photo's pieces most likely are: a hood -> hoodie, cuffs / hem ribs -> sweat, else tee."""
    base = {_base(p) for p in pieces}
    if "hood" in base or "pocket" in base:
        return "hoodie"
    if "cuff" in base or "hem" in base:
        return "sweat"
    return "tee"


def _base(piece: str) -> str | None:
    if piece in ("F", "B", "L", "R", "collar", "cuff", "hem", "hood", "pocket"):
        return piece
    if piece.startswith("cuff"):
        return "cuff"
    m = re.fullmatch(r"([LRFB])\d+", piece)
    return m.group(1) if m else None


def _strip(box, frac: float, where: str):
    x, y, w, h = box
    s = max(1, round(h * frac))
    return [x, y, w, s] if where == "top" else [x, y + h - s, w, s]


PART_OF = {"F": "front", "B": "back", "L": "lsleeve", "R": "rsleeve"}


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
        elif b in ("hood", "pocket") and P.get(b):
            box = P[b]["outline"]
        if box:
            out[p] = [int(v) for v in box]
    return out


NUMBERED = "numbered.jpg"  # a stand-in design: small numbered squares in each piece's box (step 3's preview)
NUMBER_CELL = 300          # canvas px per square (the printer's own numbered grid is 500)
NUMBER_PREFIX = {"front": "F", "back": "B", "lsleeve": "LS", "rsleeve": "RS", "hood": "H", "pocket": "P"}
NUMBER_TINTS = {  # each piece its own colour (two tints, checked), so neighbours never look alike
    "front": ((198, 220, 255), (236, 244, 255)), "back": ((255, 214, 176), (255, 240, 226)),
    "lsleeve": ((190, 236, 196), (232, 249, 234)), "rsleeve": ((226, 204, 250), (244, 236, 254)),
    "hood": ((178, 232, 232), (228, 248, 248)), "pocket": ((252, 236, 160), (254, 248, 222)),
    "collar": ((255, 196, 214), (255, 232, 240)), "band": ((210, 210, 210), (240, 240, 240)),
}
_FONT = ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf")


def numbered_design(d: Path, spec: dict, cell: int = NUMBER_CELL) -> Path:
    """A check of numbered squares (F1, F2, ... per piece box, row by row from its corner) under the template's
    seams, at half the canvas: shows how the template lies on the photo. Made once, remade when spec.json changes."""
    from PIL import ImageDraw, ImageFont

    out = d / NUMBERED
    if out.is_file() and out.stat().st_mtime >= (d / "spec.json").stat().st_mtime:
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
    def squares(box, tints, pre, line):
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

    for name, part in spec["pieces"].items():
        tints = NUMBER_TINTS.get(name, NUMBER_TINTS["front"])
        squares(part["box"], tints, NUMBER_PREFIX.get(name, name[:1].upper()), darker(tints))
        for sub, pre in (("collar", "C"), ("band", "BO")):  # the ribs inside the box: their own colour on top
            if part.get(sub):
                squares(part[sub], NUMBER_TINTS[sub], pre, darker(NUMBER_TINTS[sub]))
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
        return span(VISIBLE.get(side, BAND_VISIBLE.get(b, 1.0)))  # as its sleeve
    return span(VISIBLE.get(piece, 1.0))
FIT_PIECES = ("F", "B", "L", "R")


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


def grid_st(cols: int, rows: int) -> np.ndarray:
    """(n, 2) template fractions of the lattice nodes, row by row."""
    s, t = np.meshgrid(np.linspace(0, 1, cols + 1), np.linspace(0, 1, rows + 1))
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
              labels=None) -> np.ndarray:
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
        g = harmonic_grid(part["polygon"], box, mesh, piece, cols, rows, vis, labels)
        if g is not None:
            return g
    uv, tris, photo = mesh.uvs(), mesh.tris(), mesh.verts()
    st = grid_st(cols, rows)
    q = fit_inverse((part or {}).get("polygon") or [], box, uv, tris, piece, st, vis=vis) if piece in FIT_PIECES \
        else st
    return piece_to_photo(uv, photo, tris, q)


def grid_map(points: np.ndarray, cols: int, rows: int, mesh, grid: int = 48) -> np.ndarray:
    """A fit grid as a design map: (grid, grid, 2) template fractions (of the piece's box) of each point of the
    piece's uv lattice - uv -> photo (mesh) -> where the dragged grid lays the template there."""
    uv, tris, photo = mesh.uvs(), mesh.tris(), mesh.verts()
    g = np.linspace(0, 1, grid)
    q = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    px = piece_to_photo(uv, photo, tris, q)
    gt = grid_tris(cols, rows)
    k, bary = _locate(np.asarray(points, np.float64), gt, px)
    st = (bary[..., None] * grid_st(cols, rows)[gt[k]]).sum(1)
    return st.reshape(grid, grid, 2)


# --- the harmonic fit: the piece's mesh laid onto the template's visible outline, folding nowhere -----------------
HARMONIC = ("L", "R", "F", "B")  # sleeves: a bent arm folded the row-by-row fit at the elbow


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
    if a_end_is_A:  # a_end ~ A's top: the armhole runs B -> A along the loop
        arm_t, s1, s2, cuff_t = tarm[::-1], tA, tB[::-1], tcuff
    else:
        arm_t, s1, s2, cuff_t = tarm, tB, tA[::-1], tcuff[::-1]
    out = np.zeros((n, 2))
    for ids, tgt in ((ia, arm_t), (ic, cuff_t), (g1, s1), (g2, s2)):
        out[ids] = _along(tgt, _arc(loop_xy[ids]))
    return out


# --- the body (F / B): the same harmonic fit, its outline cut at landmarks (neck, shoulders, armpits, hem corners) ---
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
    ends = [s0, (s0 + k - 1) % n]
    neckL, neckR = sorted(ends, key=lambda i: xy[i, 0])
    # the template neckline: the short way between its ends that dips (the longer of the two is the rest)
    m = len(tl)
    a1, a2 = _span(m, lt["neckL"], lt["neckR"]), _span(m, lt["neckR"], lt["neckL"])
    t_neck = min(_arclen(tl[a1]), _arclen(tl[a2]))
    scale = _arclen(xy[_span(n, s0, (s0 + k - 1) % n)]) / max(t_neck, 1e-9)
    out = {"neckL": neckL, "neckR": neckR}
    # armholes: the sleeve-side run whose top is highest; L/R by x against the neck
    for side, sl in (("L", "R"), ("R", "L")):  # the canvas' left = the image's left = the wearer's right sleeve R
        rs = runs_of([code(sl)])
        if not rs:
            return None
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
    hem = runs_of([code("hem")])
    width = float(xy[:, 0].max() - xy[:, 0].min())
    hem = [q for q in hem if _arclen(xy[_span(n, q[0], (q[0] + q[1] - 1) % n)]) > 0.5 * width]  # a pocket over it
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
    # covered by a piece in front (a pocket): those boundary vertices stay free
    front = [code(k) for k in ("pocket",)]
    out["_covered"] = np.array([sum(d.get(c, 0) for c in front) > 0.3 for d in near])
    # an arm / hand across the body (sleeve, cuff next to the edge): covered too, below the armholes
    arm = [code(k) for k in ("L", "R", "cuff")]
    out["_armnear"] = np.array([sum(d.get(c, 0) for c in arm) > 0.3 for d in near])
    # the photo's frame cuts the piece (a tee's hem below the picture): that edge is no seam
    out["_framed"] = (xy[:, 0] <= 2) | (xy[:, 1] <= 2) | (xy[:, 0] >= w - 3) | (xy[:, 1] >= h - 3)
    out["_scale"] = scale
    return out


ARMHOLE_RUN_MAX = 1.4  # a sleeve run up to this x the neck-scaled armhole length ends at the armpit
BODY_WEIGHTS = "mvc"  # the body's harmonic weights: "mvc" (mean-value, from the photo's triangles) | "cot" | "uniform".
# Uniform weights soaked a front view's short shoulders into a thin squeezed band right under the neckline (the
# template's deep U pinned to a shallow photo neck); by the photo's geometry the squeeze spreads over the shoulders:
# squeezed px dfe2 2320 -> 446, 69f8 5692 -> 1660, 9129 3034 -> 1613, b9b8 F 90 -> 98
BODY_INSIDE = "tutte"  # the body's inside: "tps" (thin-plate through the seam points) | "tutte" (harmonic)
BODY_ORDER = ("neckL", "shoulderL", "armpitL", "botL", "botR", "armpitR", "shoulderR", "neckR")
BODY_CHORD = {"shoulderL", "armpitL", "botL", "botR", "armpitR", "shoulderR"}  # runs starting here: covers freed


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
    armnear = lp.pop("_armnear", np.zeros(n, bool))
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
    val = np.zeros((len(photo), 2))
    fixed = []
    size = float(np.hypot(*(xy.max(0) - xy.min(0))))
    for i, k in enumerate(BODY_ORDER):
        k2 = BODY_ORDER[(i + 1) % 8]
        pid = _span(n, lp[k], lp[k2])
        tgt = tl[_span(m, lt[k], lt[k2])]
        P = xy[pid]
        if scale and (framed[pid[0]] or framed[pid[-1]]) and len(tgt) > 2:
            # a side running out of the picture: only its seen length of the template's side, from the armpit
            f = min(1.0, _arclen(P) / max(_arclen(tgt) * scale, 1e-9))
            if framed[pid[-1]]:
                tgt = _along(tgt, np.linspace(0, f, len(tgt)))
            else:
                tgt = _along(tgt, np.linspace(1 - f, 1, len(tgt)))
        keep = np.ones(len(pid), bool)
        if k in BODY_CHORD and len(pid) > 2:
            a, b = P[0], P[-1]
            d = b - a
            ln = max(float(np.hypot(*d)), 1e-9)
            dev = np.abs((P[:, 0] - a[0]) * d[1] - (P[:, 1] - a[1]) * d[0]) / ln
            keep = dev <= BODY_FREE * size
            keep[[0, -1]] = True
        keep[[0, -1]] = True
        keep &= ~covered[pid]
        if k in ("armpitL", "botL", "botR"):  # the sides and the hem: an arm lying over them is no seam
            inner = np.ones(len(pid), bool)
            inner[[0, -1]] = False
            keep &= ~(armnear[pid] & inner)
        if keep.sum() < 2:
            continue
        Q = P[keep]
        t = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
        t = t / max(t[-1], 1e-9)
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
    if BODY_WEIGHTS == "uniform":
        return _tutte(tris, val, fixed)
    return _tutte_w(tris, val, fixed, photo, BODY_WEIGHTS)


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
        arm, cuff = _photo_parts(photo[loop], labels, own, arm_l, cuff_l)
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
        lu, lv = np.hypot(*u.T) + 1e-9, np.hypot(*v.T) + 1e-9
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


def bend_fit(T: np.ndarray, mesh, bend, edge_px: float = 30.0, outline=None) -> np.ndarray:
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
    if BEND_TREND == "affine" and len(Q) >= 6:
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


def harmonic_map(polygon, box, mesh, piece: str, grid: int = 128, vis=None, labels=None, bend=None):
    """harmonic_fit as a design map over the piece's uv lattice: (grid, grid, 2) canvas px (as fit_map). `bend`:
    labels read on the reference [(template canvas px, photo px)] (bend_fit)."""
    T = harmonic_fit(polygon, box, mesh, piece, vis, labels=labels)
    if T is None:
        return None
    if bend:
        ol = np.asarray(polygon, np.float64) if piece in ("F", "B") else visible_outline(polygon, box, vis)
        T = bend_solve(T, mesh, bend) if BEND_MODE == "solve" else bend_fit(T, mesh, bend, outline=ol)
    uv, tris = mesh.uvs(), mesh.tris()
    lo, hi = uv.min(0), uv.max(0)
    g = np.linspace(0, 1, grid)
    qq = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) * (hi - lo) + lo
    k, bary = _locate(uv, tris, qq)
    return (bary[..., None] * T[tris[k]]).sum(1).reshape(grid, grid, 2)


def harmonic_grid(polygon, box, mesh, piece: str, cols: int, rows: int, vis=None, labels=None) -> np.ndarray | None:
    """The harmonic fit as a step-3 grid: (n, 2) photo px of each template lattice node."""
    T = harmonic_fit(polygon, box, mesh, piece, vis, labels=labels)
    if T is None:
        return None
    bx, by, bw, bh = box
    st = grid_st(cols, rows) * (bw, bh) + (bx, by)
    tris, photo = mesh.tris(), mesh.verts()
    k, bary = _locate(T, tris, st)
    out = (bary[..., None] * photo[tris[k]]).sum(1)
    outside = bary.min(1) < -1e-6
    if outside.any():
        # a node off the mapped piece (the box's corners past the seam, under a covering arm): the nearest
        # triangle's affine carried on threw such nodes about and the saved lattice folded at the edge (b9b8 F 90 ->
        # 54); a smooth thin-plate map through the mesh carries the fit on instead
        from scipy.interpolate import RBFInterpolator
        loop = _boundary_loop(tris)
        sub = np.unique(np.r_[np.arange(0, len(T), max(1, len(T) // 300)), loop])
        f = RBFInterpolator(T[sub], photo[sub], kernel="thin_plate_spline", smoothing=1.0)
        out[outside] = f(st[outside])
    return out


def fit_maps(spec: dict, layers, pieces_crops: dict, labels=None, bends=None) -> dict:
    """{piece: fit_map} for the template's body pieces and sleeves (the ribs, hood, pocket keep their box)."""
    from fullprint.template import TriMesh

    side = {"F": "front", "B": "back", "L": "lsleeve", "R": "rsleeve"}
    out = {}
    for layer in layers:
        p = layer.piece
        if p not in FIT_PIECES or p not in pieces_crops or not isinstance(layer.mesh, TriMesh):
            continue
        part = spec["pieces"].get(side[p])
        if not part or not part.get("polygon"):
            continue
        if p in HARMONIC:
            m = harmonic_map(part["polygon"], pieces_crops[p], layer.mesh, p, vis=visible_span(p, layer, layers),
                             labels=labels, bend=(bends or {}).get(p))
        else:
            m = fit_map(part["polygon"], pieces_crops[p], layer.mesh.uvs(), layer.mesh.tris(), p,
                        vis=visible_span(p, layer, layers))
        if m is not None:
            out[p] = m
    return out
