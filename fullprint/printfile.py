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


def save_design(root, kind: str, name: str, image: Image.Image, design_id: str | None = None) -> dict:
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
    return True


# --- fitting a template piece onto a photo piece ------------------------------------------------------------------------
VISIBLE = {"L": 0.5, "R": 0.5}  # a sleeve shows its front half: the middle of the flat sleeve, not all of it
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


def _fit_profiles(polygon, box, uv: np.ndarray, tris: np.ndarray, piece: str, n: int = 256):
    """Per row of an n x n lattice: the flat piece's left / right ends (Lr, Rr) and the template seam outline's
    (Lt, Rt; a sleeve: the middle `VISIBLE` of it). None when either outline is unusable."""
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
    (Lr, Rr), _ = pr
    (Lt, Rt), _ = pt
    vis = VISIBLE.get(piece, 1.0)
    if vis < 1:  # the visible part: the middle `vis` of each row of the flat piece
        c, half = (Lt + Rt) / 2, (Rt - Lt) * vis / 2
        Lt, Rt = c - half, c + half
    return Lr, Rr, Lt, Rt


def _at(prof, q):
    return np.interp(q, np.arange(len(prof)), prof)


def fit_map(polygon, box, uv: np.ndarray, tris: np.ndarray, piece: str, grid: int = 48, n: int = 256):
    """Where each point of a photo piece's flat uv (0..1 of its rest box, a grid x grid lattice) takes the design
    from: (grid, grid, 2) canvas px. The piece's flat outline (its mesh's rest triangles) is matched to the template
    piece's seam outline (`polygon`, canvas px, inside `box` x, y, w, h) row by row: its left / right ends (smooth
    curves, robust to a hand over the edge) to the seam's - the side seams along the body's sides, a sleeve's front
    half on the sleeve seen. None when either outline is unusable (the box is then mapped whole)."""
    prof = _fit_profiles(polygon, box, uv, tris, piece, n)
    if prof is None:
        return None
    Lr, Rr, Lt, Rt = prof
    bx, by, bw, bh = box
    g = np.linspace(0, 1, grid)
    x = np.broadcast_to(g[None, :] * (n - 1), (grid, grid)).copy()
    y = np.broadcast_to(g[:, None] * (n - 1), (grid, grid)).copy()
    # across only: each row of the piece, end to end, onto the same row of the seam outline (a sleeve: its middle).
    # Down, the boxes already match (shoulder / neck to hem): fitting each column's ends too bent the rows into
    # waves following the neckline and the hem, which cloth does not do.
    s = (x + 0.5 - _at(Lr, y)) / np.maximum(_at(Rr, y) - _at(Lr, y), 1)
    xt, yt = _at(Lt, y) + s * (_at(Rt, y) - _at(Lt, y)) - 0.5, y
    return np.stack([bx + xt / (n - 1) * bw, by + yt / (n - 1) * bh], -1)


def fit_inverse(polygon, box, uv: np.ndarray, tris: np.ndarray, piece: str, st: np.ndarray, n: int = 256):
    """fit_map backwards: (k, 2) template fractions of `box` -> the piece's uv (0..1 of its rest box; past 0..1
    outside the piece). Without a usable outline the box is the piece's uv as is."""
    st = np.asarray(st, np.float64)
    prof = _fit_profiles(polygon, box, uv, tris, piece, n)
    if prof is None:
        return st.copy()
    Lr, Rr, Lt, Rt = prof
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


def auto_grid(part: dict | None, box, mesh, piece: str, cols: int, rows: int) -> np.ndarray:
    """The machine's fit as a grid: (n, 2) photo px of each template lattice node (the seam outline matched to
    the piece's outline, fit_map; a piece with no outline: its box over the piece's uv)."""
    uv, tris, photo = mesh.uvs(), mesh.tris(), mesh.verts()
    st = grid_st(cols, rows)
    q = fit_inverse((part or {}).get("polygon") or [], box, uv, tris, piece, st) if piece in FIT_PIECES else st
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


def fit_maps(spec: dict, layers, pieces_crops: dict) -> dict:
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
        m = fit_map(part["polygon"], pieces_crops[p], layer.mesh.uvs(), layer.mesh.tris(), p)
        if m is not None:
            out[p] = m
    return out
