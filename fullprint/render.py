"""Rendering an AOP template: designs sampled on the design canvas, the mockup, the previews and the print files.

A design is a `Source`: an RGBA image and how a canvas point (or a piece uv) lands on it.
- pattern: a seamless tile, `tile` canvas units wide, repeated everywhere (wraps), from `offset`.
- artwork: one image over `rect` [x, y, w, h] of the canvas (default: every printable piece), `fit` cover / contain.
- perPiece: one image per piece, over the piece's own 0..1 uv.
- printFile: one image of a print template's whole canvas (printfile.py); each piece takes its `crops` box of it.
- checker: the numbered test checkerboard (`preview?overlay=checker`), cells continuous across the pieces.

The mockup: the garment region painted the garment colour, lit by the shadow (multiply) and highlight (screen)
maps, then each layer back to front (by z: a piece in front hides what is behind it), the layer's fabric then its
print, lit the same way; outside the garment the photo. At the silhouette the photo's own garment pixels are
replaced by the backdrop around them (no light fringe on a dark colour)."""
import hashlib
import json
import io
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from fullprint.template import (Layer, LayerMap, Png, Template, TriMesh, auto_garment, fill_nearest, polygon_mask,
                                  rasterise, rasterise_tris, seams)

PIECE_COLOURS = {"F": (220, 40, 40), "B": (40, 90, 220), "L": (30, 160, 60), "R": (240, 140, 0)}
OTHER_COLOURS = [(150, 60, 200), (0, 160, 170), (200, 60, 140), (120, 120, 0), (90, 90, 90)]
MAX_PRINT_PX = 12000
UNIT_PER_INCH = {"cm": 2.54, "mm": 25.4, "in": 1.0, "inch": 1.0}

ImageReader = Callable[[str], Image.Image]


class DesignError(ValueError):
    pass


def piece_colour(layer_or_piece, i: int) -> tuple[int, int, int]:
    if isinstance(layer_or_piece, Layer):
        key = layer_or_piece.kind()
        key = layer_or_piece.piece if layer_or_piece.piece in PIECE_COLOURS else key
    else:
        key = layer_or_piece
    return PIECE_COLOURS.get(key, OTHER_COLOURS[i % len(OTHER_COLOURS)])


def parse_colour(value: str | None) -> np.ndarray:
    value = (value or "#ffffff").strip().lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    try:
        if len(value) != 6:
            raise ValueError
        return np.array([int(value[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255
    except ValueError:
        raise DesignError(f"color: a hex colour like #1a2b3c, not {value!r}") from None


DART_MAP_SMOOTH = 2.0  # map cells (of 128) the shut dart's map is smoothed over


def _rgba(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGBA"), np.float32) / 255


# --- the prepared template --------------------------------------------------------------------------------------------------
@dataclass
class Prepared:
    """A template with its photo read and every layer rasterised (built once, kept in the service's cache)."""
    template: Template
    photo: np.ndarray                 # (H, W, 3) float32 0..1
    garment: np.ndarray               # (H, W) float32 0..1, where the garment colour goes
    shadow: np.ndarray                # (H, W) float32 multiply, 1 = full light
    highlight: np.ndarray             # (H, W) float32 screen, 0 = none
    behind: np.ndarray                # (H, W, 3) the photo, its silhouette band replaced by the backdrop around it
    layers: list[Layer] = field(default_factory=list)  # back to front
    maps: list[LayerMap] = field(default_factory=list)
    px_per_unit: float = 10.0         # photo px per canvas unit
    grad: tuple[np.ndarray, np.ndarray] | None = None  # the shading's gradient (displacement)

    @property
    def size(self) -> tuple[int, int]:
        return self.photo.shape[1], self.photo.shape[0]

    @property
    def shading(self) -> np.ndarray:  # phase-1 name: the combined light
        return self.shadow + self.highlight


def _mask_of(spec, size, read: ImageReader, aa: bool = True) -> np.ndarray:
    if isinstance(spec, list):
        return polygon_mask(spec, size, aa=aa)
    img = read(spec.png).convert("L").resize(size, Image.BILINEAR)
    return np.asarray(img, np.float32) / 255


_MEMO: "OrderedDict[str, object]" = OrderedDict()


def _memo(name: str, parts, fn):
    """fn() remembered by the content of `parts` (arrays / strings): a warp-grid drag re-prepares the template with one
    piece's mesh changed - the other pieces' rasters, the backdrop and the light stay as they were."""
    h = hashlib.blake2b(name.encode(), digest_size=16)
    for part in parts:
        h.update(np.ascontiguousarray(part).tobytes() if isinstance(part, np.ndarray) else str(part).encode())
        h.update(b"|")
    key = h.hexdigest()
    hit = _MEMO.get(key)
    if hit is not None:
        _MEMO.move_to_end(key)
        return hit
    out = fn()
    _MEMO[key] = out
    while len(_MEMO) > 48:
        _MEMO.popitem(last=False)
    return out


def _rasterise(layer: Layer, size):
    """rasterise(), remembered by the layer (its mesh, placement): copies, the caller fills them in place."""
    box, pattern, uv, cover = _memo("raster", [layer.model_dump_json(), size], lambda: rasterise(layer, size))
    return box, pattern.copy(), uv.copy(), cover.copy()


def prepare(t: Template, photo: Image.Image, read: ImageReader) -> Prepared:
    rgb = np.asarray(photo.convert("RGB"))
    size = (rgb.shape[1], rgb.shape[0])
    layers = t.ordered()
    raw = []  # (layer, box, pattern, uv, alpha full-size)
    for layer in layers:
        if layer.mesh is not None and layer.printable:
            box, pattern, uv, cover = _rasterise(layer, size)
            full = np.zeros(size[::-1], np.float32)
            full[box[1]:box[3], box[0]:box[2]] = cover
            if layer.mask is None:  # the mesh's own cover, hard, so seam neighbours leave no gap
                alpha = full
            else:
                # the outline, hard and 1 px grown (under its neighbours: no seam line), the design carried there
                hard = _mask_of(layer.mask, size, read, aa=False)
                alpha = cv2.dilate(hard, np.ones((3, 3), np.uint8))
                if not isinstance(layer.mask, list):  # a pixel map: its 1 px steps would show on a slanted seam
                    alpha = np.maximum(cv2.GaussianBlur(alpha, (0, 0), 0.7), hard)
                pad = 3 if isinstance(layer.mask, list) else 24  # a painted mask strays further from the mesh (islands
                # of cloth between hair strands, a hem tail): the design carried there from the nearest mesh px
                x0, y0 = max(box[0] - pad, 0), max(box[1] - pad, 0)
                x1, y1 = min(box[2] + pad, size[0]), min(box[3] + pad, size[1])
                if not isinstance(layer.mask, list):
                    # a pixel mask IS the piece (tab 2): the mesh only says how the design bends over it, it never
                    # cuts the piece - the box takes the whole mask in, the design carried to every mask px
                    ys, xs = np.nonzero(alpha > 0)
                    if len(ys):
                        x0, y0 = min(x0, int(xs.min())), min(y0, int(ys.min()))
                        x1, y1 = max(x1, int(xs.max()) + 1), max(y1, int(ys.max()) + 1)
                pattern, uv, cover = _grow(pattern, uv, cover, box, (x0, y0, x1, y1))
                box = (x0, y0, x1, y1)
                fill_nearest([pattern, uv], cover, alpha[y0:y1, x0:x1])
                full = np.zeros(size[::-1], np.float32)
                full[y0:y1, x0:x1] = (~np.isnan(pattern[..., 0])).astype(np.float32)
                alpha = np.minimum(alpha, full)
        else:
            box, pattern, uv = (0, 0, *size), None, None
            alpha = _mask_of(layer.mask, size, read) if layer.mask is not None else np.zeros(size[::-1], np.float32)
            if layer.mask is not None and not isinstance(layer.mask, list):  # a pixel map (rib, unprinted): soft
                alpha = cv2.GaussianBlur(alpha, (0, 0), 0.7)  # steps, as the printed pieces' seams
        raw.append((layer, box, pattern, uv, alpha))
    union = np.zeros(size[::-1], np.float32)
    for *_, alpha in raw:
        union = np.maximum(union, alpha)
    region = t.colorRegionMask
    fringe = None  # an out-of-focus edge's outer half: shown as the backdrop, not the old garment
    if region == "layers":
        garment = cv2.GaussianBlur(union, (0, 0), 0.6)
    elif region == "auto":
        garment = cv2.GaussianBlur(auto_garment(rgb, union), (0, 0), 0.6)
    else:
        garment = _mask_of(region, size, read)
        if isinstance(region, Png) and float(((garment > 0.02) & (garment < 0.98)).mean()) < 1e-4:
            garment, fringe = _soft_garment(rgb, garment)  # a hard pixel map (the AOP auto build): soft like the photo
    # a matte wider than the map (an out-of-focus edge, unmixed from the photo's colours): the printed piece
    # nearest to it carries the design out there, faded by the matte
    beyond = (garment > 0.01) & (union < 0.5)
    if beyond.any():
        printed = [i for i, (layer, _, pattern, _, _) in enumerate(raw) if pattern is not None
                   and layer.mask is not None and not isinstance(layer.mask, list)]
        if printed:
            owner = np.full(union.shape, -1, np.int32)
            for i in printed:
                owner[raw[i][4] > 0.5] = i
            src = (owner < 0).astype(np.uint8)
            if src.min() == 0:
                _, near = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
                ys, xs = np.nonzero(owner >= 0)
                lut = np.full(int(near.max()) + 1, -1, np.int32)
                lut[near[ys, xs]] = owner[ys, xs]
                who = np.where(beyond, lut[near], -1)
                for i in printed:
                    ext = who == i
                    if not ext.any():
                        continue
                    layer, box, pattern, uv, alpha = raw[i]
                    x0, y0, x1, y1 = box
                    sub = ext[y0:y1, x0:x1]
                    alpha = alpha.copy()
                    alpha[y0:y1, x0:x1] = np.maximum(alpha[y0:y1, x0:x1], sub.astype(np.float32))
                    cover = (~np.isnan(pattern[..., 0])).astype(np.float32)
                    fill_nearest([pattern, uv], cover, alpha[y0:y1, x0:x1])
                    full = np.zeros(alpha.shape, np.float32)
                    full[y0:y1, x0:x1] = (~np.isnan(pattern[..., 0])).astype(np.float32)
                    raw[i] = (layer, box, pattern, uv, np.minimum(alpha, full))
    maps = []
    for layer, box, pattern, uv, alpha in raw:
        x0, y0, x1, y1 = box
        maps.append(LayerMap(layer.piece, box, (alpha * np.minimum(garment * 1.02, 1))[y0:y1, x0:x1], pattern, uv))
    photo_f = rgb.astype(np.float32) / 255
    shadow, highlight = _light(t, rgb, garment, read)
    if t.edgeFix:
        shadow = _memo("inward", [shadow, garment], lambda: _inward(shadow, garment))
        highlight = _memo("inward", [highlight, garment], lambda: _inward(highlight, garment))
        edge = garment if fringe is None else fringe
        behind = _memo("behind", [rgb, edge], lambda: _backdrop_behind(photo_f, edge))
    else:
        behind = photo_f
    grad = None
    if t.displacement > 0:
        s = cv2.GaussianBlur(shadow + highlight, (0, 0), 1.5)
        grad = (cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3) / 8)
    return Prepared(t, photo_f, garment, shadow, highlight, behind, layers, maps, _ppu(t), grad)


def _grow(pattern, uv, cover, box, new_box):
    x0, y0, x1, y1 = new_box
    h, w = y1 - y0, x1 - x0
    out_p = np.full((h, w, 2), np.nan, np.float32)
    out_u = np.full((h, w, 2), np.nan, np.float32)
    out_c = np.zeros((h, w), np.float32)
    ox, oy = box[0] - x0, box[1] - y0
    bh, bw = cover.shape
    out_p[oy:oy + bh, ox:ox + bw] = pattern
    out_u[oy:oy + bh, ox:ox + bw] = uv
    out_c[oy:oy + bh, ox:ox + bw] = cover
    return out_p, out_u, out_c


def _light(t: Template, rgb: np.ndarray, garment: np.ndarray, read: ImageReader) -> tuple[np.ndarray, np.ndarray]:
    size = (rgb.shape[1], rgb.shape[0])
    if t.shading:
        shadow = np.asarray(read(t.shading).convert("L").resize(size, Image.BILINEAR), np.float32) / 255
        highlight = (np.asarray(read(t.highlight).convert("L").resize(size, Image.BILINEAR), np.float32) / 255
                     if t.highlight else np.zeros_like(shadow))
        return shadow, highlight
    # phase-1 default: luminance over its percentile (a white garment)
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    inside = lum[garment > 0.5]
    ref = float(np.percentile(inside, t.shadingRef * 100)) if inside.size else 1.0
    shade = np.clip(1 + (lum / max(ref, 1e-3) - 1) * t.shadingStrength, 0, 1.25)
    return np.minimum(shade, 1), np.clip(shade - 1, 0, 1)


_SOFT_CACHE: "OrderedDict[str, tuple]" = OrderedDict()


def _soft_garment(rgb: np.ndarray, hard: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The garment's soft matte and the fringe the backdrop paints over, remembered by content: one save rebuilds
    the template ~20 times (every piece added / linked prepares it) on the same photo and mask, ~2 s each."""
    key = hashlib.blake2b(np.ascontiguousarray(rgb).tobytes() + np.ascontiguousarray(hard > 0.5).tobytes(),
                          digest_size=16).hexdigest()
    hit = _SOFT_CACHE.get(key)
    if hit is not None:
        _SOFT_CACHE.move_to_end(key)
        return hit
    garment = _matte(rgb, hard)
    fringe = np.maximum(np.maximum(garment, _matte(rgb, hard, wide=True)), _cloth_fringe(rgb, (hard > 0.5).astype(np.uint8)))
    _SOFT_CACHE[key] = (garment, fringe)
    while len(_SOFT_CACHE) > 8:
        _SOFT_CACHE.popitem(last=False)
    return garment, fringe


def _matte(rgb: np.ndarray, hard: np.ndarray, r: int = 2, eps: float = 4e-4, wide: bool = False) -> np.ndarray:
    """A pixel map's hard 0/1 outline made soft the way the photo's edge is (a guided filter on the photo, only
    within 2 px of the outline): a hard mask drew 1 px stair steps along every slanted edge of the mockup, the
    photo's own edge is anti-aliased. `wide`: where the photo's edge is out of focus, the whole blurred band
    (unmixed from the photo's colours) - the part of the old garment the backdrop must replace."""
    from fullprint.layers import guided_filter
    m = (hard > 0.5).astype(np.uint8)
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    band = (cv2.dilate(m, k) > 0) & (cv2.erode(m, k) == 0)
    if not band.any():
        return hard.astype(np.float32)
    guide = rgb.astype(np.float32) / 255
    soft = np.zeros(hard.shape, np.float32)
    for c in range(3):
        soft += guided_filter(guide[..., c], m.astype(np.float32), r, eps)
    soft = np.clip(soft / 3, 0, 1)
    # stay within 1 px of the map's line: the map decides where the edge is, the photo only how soft it is
    near = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8)
    soft = np.clip(soft, np.clip(near * 2 - 1, 0, 1), np.clip(near * 2, 0, 1))
    out = np.where(band, soft, m.astype(np.float32)).astype(np.float32)
    if wide:
        unmixed = _unmix_matte(rgb, m)
        if unmixed is not None:
            a, wgt = unmixed
            out = (wgt * a + (1 - wgt) * out).astype(np.float32)
    return out


def _cloth_fringe(rgb: np.ndarray, m: np.ndarray, w: int = 8) -> np.ndarray:
    """Px just outside the map (within `w`) that look more like the cloth than like the backdrop round them: the
    photo's blurred / stray garment edge, to be painted over with the backdrop (0..1, soft)."""
    p = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * w + 1, 2 * w + 1))
    near = (cv2.dilate(m, k) > 0) & (m == 0)
    if not near.any():
        return np.zeros(m.shape, np.float32)
    inner = (cv2.erode(m, np.ones((7, 7), np.uint8)) > 0).astype(np.float32)
    outer = (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * w + 1, 4 * w + 1))) == 0).astype(np.float32)

    def mean_of(mask):
        acc, den = np.zeros_like(p), np.zeros(m.shape, np.float32)
        for sigma in (8.0, 20.0, 50.0):
            num = cv2.GaussianBlur(p * mask[..., None], (0, 0), sigma)
            d = cv2.GaussianBlur(mask, (0, 0), sigma)
            use = (den < 1e-3) & (d > 1e-3)
            acc[use] = num[use] / d[use, None]
            den[use] = d[use]
        return acc, den > 0
    fg, okf = mean_of(inner)
    bg, okb = mean_of(outer)
    dfg = np.sqrt(((p - fg) ** 2).sum(-1))
    dbg = np.sqrt(((p - bg) ** 2).sum(-1))
    sep = np.sqrt(((fg - bg) ** 2).sum(-1))
    cloth = near & okf & okb & (sep > 20) & (dfg < dbg)
    # only what touches the map (a stray blob of the same colour further out is the backdrop's own)
    n, cc = cv2.connectedComponents((cloth | (m > 0)).astype(np.uint8), connectivity=8)
    keep = np.isin(cc, np.unique(cc[m > 0]))
    cloth &= keep
    return np.clip(cv2.GaussianBlur(cloth.astype(np.float32), (0, 0), 1.0) * 1.5, 0, 1) * near


def _unmix_matte(rgb: np.ndarray, m: np.ndarray, w: int = 12, min_sep: float = 50.0):
    """Where the photo's edge is out of focus (a transition several px wide), the alpha across it from the
    colours: each pixel as a mix of the cloth just inside and the backdrop just outside (both by normalized
    convolution). (alpha, weight): the weight fades to 0 where it does not apply (a sharp edge, cloth and backdrop
    of about the same colour), so the guided matte takes over without a step."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * w + 1, 2 * w + 1))
    inner = (cv2.erode(m, k) > 0).astype(np.float32)
    outer = (cv2.dilate(m, k) == 0).astype(np.float32)
    if inner.sum() < 100 or outer.sum() < 100:
        return None
    p = rgb.astype(np.float32)

    def mean_of(mask):
        acc, den = np.zeros_like(p), np.zeros(m.shape, np.float32)
        for sigma in (6.0, 16.0, 40.0):
            num = cv2.GaussianBlur(p * mask[..., None], (0, 0), sigma)
            d = cv2.GaussianBlur(mask, (0, 0), sigma)
            use = (den < 1e-3) & (d > 1e-3)
            acc[use] = num[use] / d[use, None]
            den[use] = d[use]
        return acc, den > 0
    fg, okf = mean_of(inner)
    bg, okb = mean_of(outer)
    # a plain backdrop only (a wall, a curtain out of focus): hair, a hand or a print beside the edge is not a
    # single colour the cloth fades into, unmixing there smears the print over it
    sq = (p * p * outer[..., None])
    ex2 = cv2.GaussianBlur(sq, (0, 0), 6.0) / np.maximum(cv2.GaussianBlur(outer, (0, 0), 6.0), 1e-3)[..., None]
    bg_std = np.sqrt(np.clip(ex2 - bg * bg, 0, None)).mean(-1)
    okb &= bg_std < 10.0
    d = fg - bg
    sep = (d * d).sum(-1)
    a = ((p - bg) * d).sum(-1) / np.maximum(sep, 1e-3)
    a = cv2.GaussianBlur(np.clip(a, -0.5, 1.5), (0, 0), 1.2)
    band = (cv2.dilate(m, k) > 0) & (inner == 0)
    ok = band & okf & okb & (sep > min_sep ** 2)
    # only where the transition is wide: part-way px (0.15..0.85) per px of outline, over a 31 px window, above 4
    mid = ok & (a > 0.15) & (a < 0.85)
    edge = (cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0) & (m > 0)
    box31 = lambda x: cv2.boxFilter(x.astype(np.float32), -1, (31, 31), normalize=False)  # noqa: E731
    width = box31(mid) / np.maximum(box31(edge), 1.0)
    width = cv2.GaussianBlur(width, (0, 0), 4)
    wgt = np.clip((width - 4.0) / 3.0, 0, 1) * ok
    if not (wgt > 0.5).any():
        return None
    # a ramp per stretch of edge, not per px (cloth texture would punch holes / leave blobs): over a 31 px window
    # the unmixed alpha is regressed on the signed distance to the map's line, alpha = slope * sd + offset
    sd = cv2.distanceTransform(m, cv2.DIST_L2, 3) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    fit = (ok & (a > 0.05) & (a < 0.95)).astype(np.float32)
    box = lambda x: cv2.boxFilter(x, -1, (31, 31), normalize=False)  # noqa: E731
    n, s1, s2 = box(fit), box(fit * sd), box(fit * sd * sd)
    sa, ssa = box(fit * a), box(fit * sd * a)
    den = n * s2 - s1 * s1
    slope = np.where(den > 1e-3, (n * ssa - s1 * sa) / np.maximum(den, 1e-3), 0)
    slope = np.clip(slope, 1.0 / w, 1.0)
    off = np.where(n > 0, (sa - slope * s1) / np.maximum(n, 1e-3), 0.5)
    off = np.clip(off, 0.2, 0.8)
    slope, off = cv2.GaussianBlur(slope, (0, 0), 4), cv2.GaussianBlur(off, (0, 0), 4)
    a = slope * sd + off
    wgt = cv2.GaussianBlur((wgt * (n > 20)).astype(np.float32), (0, 0), 3)
    return np.clip(a, 0, 1).astype(np.float32), wgt.astype(np.float32)


def _inward(m: np.ndarray, garment: np.ndarray) -> np.ndarray:
    """`m` at the garment's soft edge replaced by its values from just inside (normalized convolution), so the
    backdrop mixed into edge pixels does not darken / lighten the print there."""
    core = (cv2.erode((garment > 0.97).astype(np.uint8), np.ones((5, 5), np.uint8))).astype(np.float32)  # 2 px: the
    # photo's own blended edge px are darker (hand / wall mixed in): their light comes from just inside
    fill = m.copy()
    done = core > 0
    for sigma in (2.5, 6.0, 15.0):  # a wide (out-of-focus) edge is filled from further in
        num = cv2.GaussianBlur(m * core, (0, 0), sigma)
        den = cv2.GaussianBlur(core, (0, 0), sigma)
        use = ~done & (den > 1e-3)
        fill[use] = num[use] / den[use]
        done |= use
    return np.where(core > 0, m, fill).astype(np.float32)


def _backdrop_behind(photo: np.ndarray, garment: np.ndarray) -> np.ndarray:
    """The photo with the garment's edge band (and the garment) replaced by the backdrop around it (normalized
    convolution from the pixels clearly outside), so blending a new colour at the silhouette mixes it with the
    backdrop, not with the photo's old garment colour."""
    out_mask = (garment < 0.02).astype(np.float32)
    out_mask = cv2.erode(out_mask, np.ones((3, 3), np.uint8))
    acc = np.zeros_like(photo)
    den = np.zeros(garment.shape, np.float32)
    for sigma in (2.0, 6.0, 18.0):  # near first, farther where the near window is all garment
        num = cv2.GaussianBlur(photo * out_mask[..., None], (0, 0), sigma)
        d = cv2.GaussianBlur(out_mask, (0, 0), sigma)
        use = (den < 1e-3) & (d > 1e-3)
        acc[use] = (num[use] / d[use, None])
        den[use] = 1
    fill = np.where(den[..., None] > 0, acc, photo)
    return np.where(out_mask[..., None] > 0, photo, fill).astype(np.float32)


def _ppu(t: Template) -> float:
    ratios = []
    for layer in t.printable():
        if isinstance(layer.mesh, TriMesh):
            return float(t.pxPerUnit)
        g, p = layer.mesh.grid(), layer.mesh.pattern()
        for axis in (0, 1):
            dg = np.linalg.norm(np.diff(g, axis=axis), axis=-1)
            dp = np.linalg.norm(np.diff(p, axis=axis), axis=-1)
            ok = dp > 1e-9
            ratios.extend((dg[ok] / dp[ok]).ravel().tolist())
    return float(np.median(ratios)) if ratios else float(t.pxPerUnit)


# --- designs ----------------------------------------------------------------------------------------------------------------
@dataclass
class Source:
    mode: str
    image: np.ndarray | None = None                 # RGBA float32 (pattern / artwork / checker)
    rect: tuple[float, float, float, float] = (0, 0, 1, 1)  # canvas units: the image (artwork, checker) / 1 tile
    pieces: dict[str, np.ndarray] = field(default_factory=dict)

    def scaled(self, k: float) -> "Source":
        """The design on a pattern graded by `k`: an artwork / checker grows with the pieces, a pattern keeps its
        tile size (what a printer does)."""
        if self.mode in ("artwork", "checker"):
            x, y, w, h = self.rect
            return Source(self.mode, self.image, (x * k, y * k, w * k, h * k), self.pieces)
        return self


def _fit(img: np.ndarray, rect, fit: str) -> tuple[float, float, float, float]:
    x, y, w, h = rect
    ih, iw = img.shape[:2]
    s = (max if fit == "cover" else min)(w / iw, h / ih)
    nw, nh = iw * s, ih * s
    return x + (w - nw) / 2, y + (h - nh) / 2, nw, nh


def _limit(img: np.ndarray, width_px: float) -> np.ndarray:
    """Down-sampled (INTER_AREA) to about `width_px` wide when it is much larger: no aliasing in the remap."""
    h, w = img.shape[:2]
    if width_px >= w * 0.75 or width_px < 8:
        return img
    nw = max(int(round(width_px)), 8)
    return cv2.resize(img, (nw, max(int(round(h * nw / w)), 8)), interpolation=cv2.INTER_AREA)


def make_source(prep: Prepared, design: dict, read: ImageReader, ppu: float | None = None) -> Source:
    """A design request ({mode, ...}) as a Source, its images sized for `ppu` px per canvas unit."""
    ppu = (ppu or prep.px_per_unit) * 1.5
    mode = design.get("mode")
    t = prep.template
    try:
        if mode == "pattern":
            tile = float(design.get("tile", 20))
            if tile <= 0:
                raise DesignError("design.tile: the tile width in pattern units, > 0")
            img = _limit(_rgba(read(_need(design, "image"))), tile * ppu)
            ox, oy = design.get("offset", (0, 0))
            return Source("pattern", img, (float(ox), float(oy), tile, tile * img.shape[0] / img.shape[1]))
        if mode == "artwork":
            x0, y0, x1, y1 = t.pattern_bbox()
            rect = tuple(design.get("rect") or (x0, y0, x1 - x0, y1 - y0))
            img = _rgba(read(_need(design, "image")))
            rect = _fit(img, rect, design.get("fit", "cover"))
            return Source("artwork", _limit(img, rect[2] * ppu), rect)
        if mode == "perPiece":
            pieces = design.get("pieces") or {}
            if not isinstance(pieces, dict) or not pieces:
                raise DesignError("design.pieces: {piece: image} for at least one printable piece")
            known = {layer.piece for layer in t.printable()}
            unknown = set(pieces) - known
            if unknown:
                raise DesignError(f"design.pieces: no printable piece {sorted(unknown)} (have {sorted(known)})")
            return Source("perPiece", pieces={p: _rgba(read(src)) for p, src in pieces.items()})
        if mode == "printFile":  # one image of a print template's canvas: each piece its crop of it
            crops = design.get("crops") or {}
            if not isinstance(crops, dict) or not crops:
                raise DesignError("design.crops: {piece: [x, y, w, h] fractions of the canvas} (or a print template)")
            src_name = str(_need(design, "image"))
            ready = {layer.piece for layer in t.printable()}
            maps = design.get("maps") or {}
            key = [src_name, json.dumps(crops, sort_keys=True), json.dumps(design.get("place")), sorted(ready),
                   json.dumps(design.get("darts"), sort_keys=True)] + [
                np.asarray(maps[p], np.float32) for p in sorted(maps)]
            # the pieces cut once per design / fit: a whole-canvas design is 12000 px wide, one render needs ~1600
            return Source("perPiece", pieces=_memo("printFile", key, lambda: _print_pieces(read, src_name, crops,
                                                                                         design, ready)))
        if mode == "checker":
            return checker(t, design.get("cell"))
    except ValueError as exc:
        if isinstance(exc, DesignError):
            raise
        raise DesignError(str(exc)) from None
    raise DesignError("design.mode: pattern, artwork, perPiece, printFile or checker")


def _print_pieces(read: ImageReader, src_name: str, crops: dict, design: dict, ready: set) -> dict:
    """The pieces of a whole-canvas design (`crops` boxes, or `maps` fits, of the canvas fractions `place` covers)."""
    def scaled():  # a piece takes <= 1600 px of a box ~1/4 of the canvas wide: 6400 px is enough (shared by all)
        pil = read(src_name)
        if pil.width > 6400:
            pil = pil.convert("RGB").resize((6400, max(1, round(pil.height * 6400 / pil.width))), Image.BILINEAR)
        return _rgba(pil)
    img = _memo("printDesign", [src_name], scaled)
    ih, iw = img.shape[:2]
    # where the image lies on the canvas (fractions; a file not of the canvas's shape is placed by the editor)
    px_, py_, pw_, ph_ = (float(v) for v in (design.get("place") or (0, 0, 1, 1)))
    maps = design.get("maps") or {}
    pieces = {}
    for p, box in crops.items():
        if p not in ready:
            continue
        m = maps.get(p)
        if m is not None:  # fitted: each uv of the piece takes the design from its own canvas point
            x, y, w, h = (float(v) for v in box)
            W = int(np.clip(w * iw / max(pw_, 1e-6), 256, 1600))
            H = int(np.clip(W * h / max(w, 1e-9) * (ih / iw) * (pw_ / max(ph_, 1e-6)), 64, 2400))
            dart = (design.get("darts") or {}).get(p)
            if dart:  # a sewn-shut dart: the map is spread out with the dart closed, so the photo's centre seam is
                # where the notch's two sides meet - not a strip of the notch's print between them, nor a smear
                # (opened again, every point lies outside the notch: dart_snap's squeeze on top of that crushed a
                # strip of real print up to ~350 px wide into a dark wedge under the button, cap01front's CR4)
                from fullprint.printfile import dart_close
                cw = np.asarray(dart["canvas"], np.float64)
                d = {k: np.asarray(dart[k], np.float64) for k in ("apex", "a", "b")}
                m0 = np.asarray(m, np.float64)
                shut = (dart_close(m0.reshape(-1, 2) * cw, d) / cw).reshape(m0.shape).astype(np.float32)
                # smoothed while shut (one cloth there, no jump to blur): the fit is linear per mesh triangle, so the
                # line where the two sides meet ran as a stair of 10-15 px steps, triangle by triangle
                sig = DART_MAP_SMOOTH * shut.shape[0] / 128
                shut = cv2.GaussianBlur(shut, (0, 0), sig, borderType=cv2.BORDER_REPLICATE)
                mm = cv2.resize(shut, (W, H), interpolation=cv2.INTER_CUBIC)
                flat = dart_close(mm.reshape(-1, 2).astype(np.float64) * cw, d, inverse=True)
                mm = (flat / cw).astype(np.float32).reshape(mm.shape)
            else:
                mm = cv2.resize(np.asarray(m, np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            mx = ((mm[..., 0] - px_) / pw_ * iw - 0.5).astype(np.float32)
            my = ((mm[..., 1] - py_) / ph_ * ih - 0.5).astype(np.float32)
            src = _limit(img, W * 2.5) if iw > W * 3 else img
            k = src.shape[1] / iw
            pieces[p] = cv2.remap(src, mx * k + (k - 1) * 0.5, my * k + (k - 1) * 0.5, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT)
            continue
        x, y, w, h = (float(v) for v in box)
        x, y, w, h = (x - px_) / pw_, (y - py_) / ph_, w / pw_, h / ph_
        x0, y0 = int(np.clip(round(x * iw), 0, iw - 1)), int(np.clip(round(y * ih), 0, ih - 1))
        x1, y1 = int(np.clip(round((x + w) * iw), x0 + 1, iw)), int(np.clip(round((y + h) * ih), y0 + 1, ih))
        pieces[p] = _limit(np.ascontiguousarray(img[y0:y1, x0:x1]), 2048)
    if not pieces:
        raise DesignError("design.crops: none of them is a printable piece of this template")
    return pieces


def _need(design: dict, key: str):
    if not design.get(key):
        raise DesignError(f"design.{key} is required for mode {design.get('mode')}")
    return design[key]


def sample(src: Source, lm: LayerMap, shift: np.ndarray | None = None) -> np.ndarray:
    """The design over the layer's box: (h, w, 4) RGBA float32, transparent where the mesh does not reach.
    `shift`: (h, w, 2) canvas units added to the pattern points (displacement)."""
    h, w = lm.alpha.shape
    if lm.pattern is None:
        return np.zeros((h, w, 4), np.float32)
    if src.mode == "perPiece":
        img = src.pieces.get(lm.piece)
        if img is None:
            return np.zeros((h, w, 4), np.float32)
        coords, border = lm.uv * (img.shape[1], img.shape[0]) - 0.5, cv2.BORDER_REPLICATE
    else:
        img = src.image
        x, y, rw, rh = src.rect
        pat = lm.pattern if shift is None else lm.pattern + shift
        coords = (pat - (x, y)) / (rw, rh) * (img.shape[1], img.shape[0]) - 0.5
        border = cv2.BORDER_WRAP if src.mode == "pattern" else cv2.BORDER_CONSTANT
    valid = ~np.isnan(coords[..., 0])
    coords = np.where(valid[..., None], coords, -10.0).astype(np.float32)
    out = cv2.remap(img, coords[..., 0], coords[..., 1], cv2.INTER_LINEAR, borderMode=border, borderValue=(0, 0, 0, 0))
    out[~valid] = 0
    return out


# --- the mockup -------------------------------------------------------------------------------------------------------------
def _lit(c: np.ndarray, shadow: np.ndarray, highlight: np.ndarray) -> np.ndarray:
    """A colour under the photo's light: multiplied by the shadow, then the highlight screened in."""
    return 1 - (1 - np.clip(c * shadow, 0, 1)) * (1 - highlight)


def mockup(prep: Prepared, src: Source | None, colour: str | None = None, displace: float | None = None) -> np.ndarray:
    """(H, W, 3) uint8."""
    c = parse_colour(colour)
    sh, hi = prep.shadow[..., None], prep.highlight[..., None]
    g = prep.garment[..., None]
    out = prep.behind * (1 - g) + _lit(c, sh, hi) * g
    disp = prep.template.displacement if displace is None else displace
    for layer, lm in zip(prep.layers, prep.maps):
        x0, y0, x1, y1 = lm.box
        part, s, h_ = out[y0:y1, x0:x1], sh[y0:y1, x0:x1], hi[y0:y1, x0:x1]
        a = lm.alpha[..., None]
        part = part * (1 - a) + _lit(c, s, h_) * a  # this layer's fabric covers the ones behind it
        if layer.ready() and src is not None:
            shift = None
            if disp and prep.grad is not None:
                gx, gy = prep.grad[0][y0:y1, x0:x1], prep.grad[1][y0:y1, x0:x1]
                shift = np.stack([gx, gy], -1) * (disp / prep.px_per_unit)
            d = sample(src, lm, shift)
            pa = a * d[..., 3:]
            part = part * (1 - pa) + _lit(d[..., :3], s, h_) * pa
        out[y0:y1, x0:x1] = part
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def resize_max(img: np.ndarray, max_size: int | None) -> np.ndarray:
    h, w = img.shape[:2]
    if not max_size or max(h, w) <= max_size:
        return img
    k = max_size / max(h, w)
    return cv2.resize(img, (max(int(w * k), 1), max(int(h * k), 1)), interpolation=cv2.INTER_AREA)


def render(prep: Prepared, design: dict, read: ImageReader, colour: str | None = None,
           max_size: int | None = None, displace: float | None = None) -> tuple[Image.Image, float]:
    """The mockup and its time (ms, design read + render)."""
    t0 = time.perf_counter()
    src = make_source(prep, design, read)
    img = resize_max(mockup(prep, src, colour, displace), max_size)
    return Image.fromarray(img), (time.perf_counter() - t0) * 1000


# --- previews ---------------------------------------------------------------------------------------------------------------
def _canvas_outline(layer: Layer) -> np.ndarray:
    return layer.pattern_points()[layer.mesh.loop()]


def checker(t: Template, cell: float | None = None, cell_px: int = 72) -> Source:
    """The numbered checkerboard over the design canvas: global cells (so they run on across every seam), each
    labelled <piece><column letter><row number> counted from the piece's own top left cell, the white cells tinted
    the piece's colour."""
    try:
        x0, y0, x1, y1 = t.pattern_bbox()
    except ValueError as exc:
        raise DesignError(str(exc)) from None
    layers = t.printable()
    if cell is None:
        widths = [np.ptp(layer.pattern_points()[:, 0]) for layer in layers]
        cell = float(np.max(widths)) / 9
    cell = float(cell)
    if cell <= 0:
        raise DesignError("design.cell: > 0")
    cols, rows = int(np.ceil((x1 - x0) / cell)) + 1, int(np.ceil((y1 - y0) / cell)) + 1
    if cols * rows > 40000:
        raise DesignError("design.cell: too small for this pattern (over 40000 cells)")
    w, h = cols * cell_px, rows * cell_px
    img = np.full((h, w, 3), 255, np.uint8)
    polys = [(layer, (_canvas_outline(layer) - (x0, y0)) / cell * cell_px) for layer in layers]
    owner = np.full((h, w), -1, np.int16)
    for i, (_, poly) in enumerate(polys):
        cv2.fillPoly(owner, [np.rint(poly).astype(np.int32)], i)
    # the tint runs on a few px past each outline: the photo's mask edge (1 px grown, holes round a hand) samples
    # just outside the piece on the canvas, and an untinted white there read as a white halo on the mockup
    tint_owner = owner.copy()
    if (owner >= 0).any() and (owner < 0).any():
        dist, near = cv2.distanceTransformWithLabels((owner < 0).astype(np.uint8), cv2.DIST_L2, 3,
                                                     labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(owner >= 0)
        lut = np.full(int(near.max()) + 1, -1, np.int16)
        lut[near[ys, xs]] = owner[ys, xs]
        grow = (owner < 0) & (dist <= max(4, cell_px // 8))
        tint_owner[grow] = lut[near[grow]]
    for i, (layer, _) in enumerate(polys):
        tint = np.array(piece_colour(layer, i), np.float32)
        img[tint_owner == i] = (255 * 0.72 + tint * 0.28).astype(np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2:
                img[r * cell_px:(r + 1) * cell_px, c * cell_px:(c + 1) * cell_px] = 20
    first = {i: (int(poly[:, 0].min() // cell_px), int(poly[:, 1].min() // cell_px)) for i, (_, poly) in enumerate(polys)}
    font = cv2.FONT_HERSHEY_SIMPLEX
    for r in range(rows):
        for c in range(cols):
            cy, cx = r * cell_px + cell_px // 2, c * cell_px + cell_px // 2
            i = int(owner[cy, cx])
            if i < 0:
                continue
            layer = polys[i][0]
            fc, fr = first[i]
            label = f"{layer.piece}{_letters(c - fc)}{r - fr + 1}"
            colour = piece_colour(layer, i) if (r + c) % 2 else (0, 0, 0)
            scale = cell_px / 90 * (1 if len(label) <= 4 else 0.8 if len(label) <= 6 else 0.6)
            (tw, th), _ = cv2.getTextSize(label, font, scale, 2)
            cv2.putText(img, label, (cx - tw // 2, cy + th // 2), font, scale, colour, 2, cv2.LINE_AA)
    rgba = np.concatenate([img.astype(np.float32) / 255, np.ones((h, w, 1), np.float32)], -1)
    return Source("checker", rgba, (x0, y0, cols * cell, rows * cell))


def _letters(i: int) -> str:
    s, i = "", max(i, 0)
    while True:
        s = chr(ord("A") + i % 26) + s
        i = i // 26 - 1
        if i < 0:
            return s


def _seam_points(t: Template) -> set:
    out = set()
    for s in t.seams:
        try:
            ma, mb = t.layer(s.a).mesh, t.layer(s.b).mesh
        except KeyError:
            continue
        va = ma.verts()
        for ia, _ in s.pairs:
            if ia < len(va):
                out.add(tuple(np.rint(va[ia] * 2).astype(int)))
    if not out:  # phase-1 grids: shared boundary nodes
        edges = {}
        for layer in t.printable():
            v = layer.mesh.verts()[layer.mesh.loop()]
            edges[layer.piece] = {tuple(np.rint(p * 2).astype(int)) for p in v}
        names = list(edges)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                out |= edges[a] & edges[b]
    return out


def grid_overlay(prep: Prepared) -> np.ndarray:
    """The photo with every mesh drawn (edges, vertices), seam vertices in yellow, pins (white dot = where the pin
    holds the design, a line from where that point was before the solve) and each piece's grain arrow."""
    img = (prep.photo * 255).astype(np.uint8).copy()
    shift = 4
    k = 1 << shift
    shared = _seam_points(prep.template)
    for i, layer in enumerate(prep.layers):
        if layer.mesh is None:
            continue
        colour = piece_colour(layer, i)
        mesh = layer.mesh
        v = mesh.verts()
        fixed = np.rint(v * k).astype(np.int32)
        tris = mesh.tris()
        lines = {tuple(sorted((int(a), int(b)))) for t3 in tris for a, b in ((t3[0], t3[1]), (t3[1], t3[2]), (t3[2], t3[0]))}
        for a, b in lines:
            cv2.line(img, tuple(fixed[a]), tuple(fixed[b]), colour, 1, cv2.LINE_AA, shift)
        for p in v:
            on_seam = tuple(np.rint(p * 2).astype(int)) in shared
            cv2.circle(img, tuple(np.rint(p * k).astype(int)), (3 if on_seam else 1) * k,
                       (255, 220, 0) if on_seam else colour, -1, cv2.LINE_AA, shift)
        if isinstance(mesh, TriMesh) and layer.pins:
            rest = mesh.rest_pts()
            lo, hi = rest.min(0), rest.max(0)
            from fullprint.geometry import locate_in  # noqa: PLC0415 - geometry imports template only
            for pin in layer.pins:
                ids, wts = locate_in(rest, tris, lo + np.asarray(pin.src) * (hi - lo))
                before = (mesh.base_verts()[ids] * wts[:, None]).sum(0)
                cv2.arrowedLine(img, tuple(np.rint(before * k).astype(int)), tuple(np.rint(np.asarray(pin.dst) * k)
                                                                                    .astype(int)),
                                (255, 255, 255), 2, cv2.LINE_AA, shift, 0.25)
                cv2.circle(img, tuple(np.rint(np.asarray(pin.dst) * k).astype(int)), 6 * k, (0, 0, 0), -1,
                           cv2.LINE_AA, shift)
                cv2.circle(img, tuple(np.rint(np.asarray(pin.dst) * k).astype(int)), 4 * k, (255, 255, 255), -1,
                           cv2.LINE_AA, shift)
        centre = v.mean(0)
        a = np.radians(layer.grain + layer.placement.rotate)
        tip = centre + 40 * np.array([np.sin(a), -np.cos(a)])
        cv2.arrowedLine(img, tuple(np.rint(centre * k).astype(int)), tuple(np.rint(tip * k).astype(int)),
                        (0, 0, 0), 2, cv2.LINE_AA, shift, 0.3)
        _label(img, layer.piece, centre + (0, 18), colour)
    return img


def masks_overlay(prep: Prepared) -> np.ndarray:
    """The layers coloured where they are visible (what is in front hides what is behind), the garment region
    greyed, each labelled with its z."""
    out = prep.photo * 0.55
    g = prep.garment[..., None]
    out = out + g * 0.15
    for i, (layer, lm) in enumerate(zip(prep.layers, prep.maps)):
        x0, y0, x1, y1 = lm.box
        colour = np.array(piece_colour(layer, i), np.float32) / 255
        a = lm.alpha[..., None] * (0.6 if layer.printable else 0.35)
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - a) + colour * a
    img = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    vis = visible(prep)
    for i, (layer, lm) in enumerate(zip(prep.layers, prep.maps)):
        ys, xs = np.nonzero(vis[layer.piece] > 0.5)
        if len(xs):
            z = layer.z if layer.z is not None else prep.template.layers.index(layer) * 10
            name = f"{layer.piece} z{z:g}" + ("" if layer.printable else " (no print)")
            _label(img, name, (np.median(xs), np.median(ys)), (255, 255, 255))
    return img


def visible(prep: Prepared) -> dict[str, np.ndarray]:
    """Per piece, the full-size mask of where it is seen (its alpha times what the pieces in front leave)."""
    h, w = prep.garment.shape
    left = np.ones((h, w), np.float32)
    out = {}
    for layer, lm in reversed(list(zip(prep.layers, prep.maps))):
        full = np.zeros((h, w), np.float32)
        lm.paste(full, lm.alpha)
        out[layer.piece] = full * left
        left = left * (1 - full)
    return out


def _label(img, text, centre, colour):
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, max(img.shape[1] / 1400, 0.5)
    (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
    org = (int(centre[0] - tw / 2), int(centre[1] + th / 2))
    cv2.putText(img, text, org, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, colour, 2, cv2.LINE_AA)


def preview(prep: Prepared, overlay: str = "checker", max_size: int | None = None) -> Image.Image:
    if overlay == "checker":
        img = mockup(prep, checker(prep.template), "#ffffff")
    elif overlay == "grid":
        img = grid_overlay(prep)
    elif overlay == "masks":
        img = masks_overlay(prep)
    elif overlay == "garment":
        g = prep.garment[..., None]
        img = (np.clip(prep.photo * (0.25 + 0.75 * g) + np.array([0, 0.25, 0.4]) * (1 - g) * 0.6, 0, 1) * 255
               ).astype(np.uint8)
    elif overlay == "shading":
        img = (np.clip(np.stack([prep.shadow, prep.shadow, prep.shadow], -1) * 0.8 + prep.highlight[..., None] * 0.6,
                       0, 1) * 255).astype(np.uint8)
    elif overlay == "checker+grid":
        base = mockup(prep, checker(prep.template), "#ffffff").astype(np.float32) / 255
        tmp = Prepared(prep.template, base, prep.garment, prep.shadow, prep.highlight, prep.behind, prep.layers,
                       prep.maps, prep.px_per_unit, prep.grad)
        img = grid_overlay(tmp)
    else:
        raise DesignError("overlay: checker, grid, masks, garment, shading or checker+grid")
    return Image.fromarray(resize_max(img, max_size))


# --- print files ------------------------------------------------------------------------------------------------------------
@dataclass
class PrintFile:
    piece: str
    image: Image.Image
    shape: str                  # "block" (an uploaded pattern block) or "mesh-outline (fallback)"
    cutline_svg: str | None = None


def print_files(prep: Prepared, design: dict, read: ImageReader, size: str | None = None,
                dpi: float = 150) -> list[PrintFile]:
    """One RGBA PNG per printable piece, flat, at `dpi`: with the piece's pattern block for `size` when one is
    uploaded (the cut line grown by its bleed; a cut-line SVG with the notches alongside), else the mesh's outline
    on the canvas graded by the size's scale (labelled fallback). Transparent outside the shape."""
    t = prep.template
    k = 1.0
    if size:
        if size not in t.sizes and not any(size in layer.blocks for layer in t.layers):
            raise DesignError(f"size: one of {sorted(t.sizes) or 'none (the template has no sizes)'}")
        k = float(t.sizes.get(size, 1.0))
    if not 10 <= dpi <= 600:
        raise DesignError("dpi: 10..600")
    ppu = dpi / UNIT_PER_INCH.get(t.unit, 1.0)
    src = make_source(prep, design, read, ppu=ppu / 1.5).scaled(k)
    out = []
    for layer in t.printable():
        block = layer.blocks.get(size or "") or (layer.blocks.get("default") if not size else None)
        if block is not None:
            out.append(_block_file(layer, block, src, k, ppu))
        else:
            out.append(_outline_file(layer, src, k, ppu, dpi))
    return out


def _outline_file(layer: Layer, src: Source, k: float, ppu: float, dpi: float) -> PrintFile:
    rest = layer.mesh.rest_pts() * k
    canvas = layer.placement.apply(rest, layer.rest_centre() * k)
    lo = rest.min(0)
    span = rest.max(0) - lo
    w, h = int(np.ceil(span[0] * ppu)) + 1, int(np.ceil(span[1] * ppu)) + 1
    if max(w, h) > MAX_PRINT_PX:
        raise DesignError(f"piece {layer.piece}: {w}x{h} px at {dpi} dpi, over {MAX_PRINT_PX}: lower the dpi")
    box, (pattern, uv), cover = rasterise_tris((rest - lo) * ppu, [canvas, layer.mesh.uvs()], layer.mesh.tris(),
                                               (w, h), pad=0)
    lm = LayerMap(layer.piece, box, cover, pattern, uv)
    d = sample(src, lm)
    d[..., 3] *= cover
    full = np.zeros((h, w, 4), np.float32)
    lm.paste(full, d)
    img = Image.fromarray((np.clip(full, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")
    return PrintFile(layer.piece, img, "mesh-outline (fallback: no pattern block uploaded for this size)")


def _block_file(layer: Layer, block, src: Source, k: float, ppu: float) -> PrintFile:
    cut = np.asarray(block.cut, np.float64)
    bleed = float(block.bleed)
    lo = cut.min(0) - bleed
    hi = cut.max(0) + bleed
    w, h = int(np.ceil((hi - lo)[0] * ppu)) + 1, int(np.ceil((hi - lo)[1] * ppu)) + 1
    if max(w, h) > MAX_PRINT_PX:
        raise DesignError(f"piece {layer.piece}: {w}x{h} px, over {MAX_PRINT_PX}: lower the dpi")
    # the block's centre on the piece's (graded) rest centre, then the piece's placement
    rest = layer.mesh.rest_pts() * k
    rc = (rest.min(0) + rest.max(0)) / 2
    bc = (cut.min(0) + cut.max(0)) / 2
    xs, ys = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    q = np.stack([xs, ys], -1) / ppu + lo  # block units
    rest_pt = q - bc + rc
    canvas = layer.placement.apply(rest_pt.reshape(-1, 2), rc).reshape(h, w, 2)
    span = np.maximum(rest.max(0) - rest.min(0), 1e-9)
    uv = (rest_pt - rest.min(0)) / span
    shape = polygon_mask((cut - lo) * ppu, (w, h))
    if bleed > 0:
        r = max(int(round(bleed * ppu)), 1)
        shape = cv2.dilate(shape, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    lm = LayerMap(layer.piece, (0, 0, w, h), shape, canvas.astype(np.float32), uv.astype(np.float32))
    d = sample(src, lm)
    d[..., 3] *= shape
    img = Image.fromarray((np.clip(d, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")
    return PrintFile(layer.piece, img, "block", _cutline_svg(cut, block, lo, hi, bleed))


def _cutline_svg(cut, block, lo, hi, bleed) -> str:
    w, h = hi - lo
    pts = " ".join(f"{x - lo[0]:.3f},{y - lo[1]:.3f}" for x, y in cut)
    notches = "".join(f'<line x1="{a[0] - lo[0]:.3f}" y1="{a[1] - lo[1]:.3f}" x2="{b[0] - lo[0]:.3f}" '
                      f'y2="{b[1] - lo[1]:.3f}" stroke="#d00" stroke-width="0.08"/>' for a, b in block.notches)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.3f} {h:.3f}" width="{w:.3f}cm" '
            f'height="{h:.3f}cm"><polygon points="{pts}" fill="none" stroke="#000" stroke-width="0.05"/>'
            f'{notches}<!-- bleed {bleed} --></svg>')


def report(prep: Prepared) -> dict:
    t = prep.template
    vis = visible(prep)
    pieces = []
    for layer in t.layers:
        info = {"piece": layer.piece, "code": layer.kind(), "printable": layer.printable, "z": layer.z,
                "mesh": None if layer.mesh is None else ("tri" if isinstance(layer.mesh, TriMesh) else "grid"),
                "pins": len(layer.pins), "placement": layer.placement.model_dump(), "grain": layer.grain,
                "blocks": sorted(layer.blocks)}
        m = vis.get(layer.piece)
        if m is not None:
            info["visible_px"] = int((m > 0.5).sum())
        if layer.mesh is not None:
            info["vertices"] = len(layer.mesh.verts())
        pieces.append(info)
    return {"size": list(prep.size), "pieces": pieces, "seams": seams(t), "px_per_unit": round(prep.px_per_unit, 3),
            "unit": t.unit, "sizes": t.sizes}


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG", compress_level=1)
    return buf.getvalue()


__all__ = ["Prepared", "Source", "DesignError", "PrintFile", "prepare", "make_source", "mockup", "render", "preview",
           "print_files", "checker", "report", "visible", "Layer"]
