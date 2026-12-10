"""The automatic build: one photo in, a published template out; a person only touches it up in the editor.

Default (`method="paint"`): the image model repaints the photo as a flat-colour map of the sewn panels, turned into
pixel-exact layers by fullprint/layers.py (see there). The older `method="outline"` below asks a vision model
for outline coordinates instead (imprecise: borders off by 10-30 px); kept as a fallback.

1. look      the AI reads the photo once: the garment's box, a rough outline of every visible piece (code, printable,
             z: what is in front), the things in front of the garment (arms, hands, hair, jewellery), the seams.
2. segment   GrabCut seeded by those outlines (garment deep inside them, background far outside), skin and the
             things in front taken out.
3. pieces    every garment pixel goes to a piece: the front-most AI outline holding it, else the nearest one; each
             piece's outline is then its region's contour, so the pieces tile the garment exactly (no gap, no
             overlap) while their borders follow the AI's. A mesh is fitted to each printable piece.
4. seams     the AI's seam pairs (else body-sleeve pairs that touch) linked along their shared border.
5. light     the shading extracted (shadow + highlight, any colour); a little displacement so the print follows
             the cloth; the scale (px per cm) from the front's visible width.
6. review    (optional, `review_rounds`) the AI compares the photo with the pieces and the checker preview and may
             return corrected outlines / z, rebuilt as in 3-5.
Then publish. Every step is logged (ms, AI cost) in the report."""
import io
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from fullprint import prompt_rules
from fullprint.layers import PAINT_PROMPT, cutouts, overlay, pieces_of, split_cuffs
from fullprint import quality
from fullprint.layers import build as build_layers
from fullprint.segment import occluder_mask
from fullprint.template import CODES, Png, polygon_mask

LOOK_SIZE = 1024  # the AI sees the photo at most this big
FRONT_WIDTH_CM = 52.0  # an adult tee / sweatshirt front, seen from the front (sets px per cm)

PIECE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "piece": {"type": "STRING"},
        "code": {"type": "STRING", "enum": list(CODES)},
        "printable": {"type": "BOOLEAN"},
        "z": {"type": "NUMBER"},
        "polygon": {"type": "ARRAY", "items": {"type": "ARRAY", "items": {"type": "NUMBER"}}},
    },
    "required": ["piece", "code", "printable", "z", "polygon"],
}
LOOK_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "garment": {"type": "STRING"},
        "colour": {"type": "STRING"},
        "garment_box": {"type": "ARRAY", "items": {"type": "NUMBER"}},
        "pieces": {"type": "ARRAY", "items": PIECE_SCHEMA},
        "occluders": {"type": "ARRAY", "items": {"type": "ARRAY", "items": {"type": "ARRAY", "items": {"type": "NUMBER"}}}},
        "seams": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {"a": {"type": "STRING"},
                                                                               "b": {"type": "STRING"}},
                                              "required": ["a", "b"]}},
        "notes": {"type": "STRING"},
    },
    "required": ["garment", "colour", "garment_box", "pieces", "occluders", "seams", "notes"],
}
REVIEW_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "score": {"type": "NUMBER"},
        "problems": {"type": "ARRAY", "items": {"type": "STRING"}},
        "pieces": {"type": "ARRAY", "items": PIECE_SCHEMA},
        "occluders": {"type": "ARRAY", "items": {"type": "ARRAY", "items": {"type": "ARRAY", "items": {"type": "NUMBER"}}}},
    },
    "required": ["score", "problems", "pieces", "occluders"],
}

LOOK_PROMPT = """You prepare an all-over-print (cut-and-sew) mockup template from a product photo of a person wearing a
garment. Image 1 is the photo, {w}x{h} px. Image 2 is the same photo with a coordinate grid (labels in px).
All coordinates you return are pixels of this {w}x{h} image, x to the right, y down.

Return:
- garment: what it is (e.g. "short-sleeve t-shirt"); colour: its colour.
- garment_box: [x0, y0, x1, y1] tightly around the garment only (not trousers, not the background).
- pieces: every VISIBLE part of the garment as a separate piece, each with a polygon of 10-40 points tracing its
  visible outline closely (clockwise). Use the piece names and codes:
    F = front body (code F), B = back body seen inside the neck or around the sides (code B),
    L = the wearer's LEFT sleeve (it is on the VIEWER'S RIGHT in a front view, code L),
    R = the wearer's RIGHT sleeve (on the viewer's left, code R),
    collar (code collar), cuffL / cuffR (code cuff), hem (code hem), hood, pocket (code pocket).
  printable: true for F, B, L, R, hood, pocket; false for collar / cuff / hem rib bands.
  z: draw order, higher = in front. Usually B 5, F 10, sleeves 20, rib bands 30; a sleeve or arm crossing in
  front of the body gets a higher z than F; a part hidden behind another gets a lower z.
  Each piece polygon is its WHOLE outline as seen, so where a sleeve meets the body both polygons follow the same
  seam line (shared border). Do not leave gaps between neighbouring pieces. Trace the garment's real silhouette
  against the background. A short sleeve ends at its hem; a long sleeve at its cuff.
- occluders: polygons of things IN FRONT of the garment that must stay on top: arms, hands, hair, a necklace or
  pendant, a bag strap. Empty if none. Small thin things (a chain) as a thin polygon along them.
- seams: pairs of printable pieces sewn together and visible here, e.g. {{"a": "F", "b": "L"}}.
- notes: anything unusual (one sentence)."""

REVIEW_PROMPT = """You check an automatic mockup template. Image 1: the original photo ({w}x{h} px). Image 2: the
pieces found (coloured, labelled with their z: higher = in front). Image 3: a numbered checkerboard printed on the
printable pieces (it should cover the whole printable garment, follow its silhouette, stop at skin / hair /
jewellery, and run on across seams). Coordinates are pixels of this {w}x{h} image.

Current pieces (name, code, printable, z, outline points): {pieces}

Score the template 0-10 (10 = ready to sell mockups with). List the problems you see. If the score is below 8,
return the corrected FULL list of pieces (same format: every piece with its full outline polygon, 10-40 points) and
the occluders (things in front of the garment) - otherwise return empty lists."""


def _small(img: Image.Image) -> tuple[Image.Image, float]:
    k = min(1.0, LOOK_SIZE / max(img.size))
    return (img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS) if k < 1 else img.copy()), k


def _gridded(img: Image.Image, step: int = 100) -> Image.Image:
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    for x in range(0, out.width, step):
        d.line([(x, 0), (x, out.height)], fill=(0, 255, 255), width=1)
        d.text((x + 2, 2), str(x), fill=(255, 0, 0))
    for y in range(0, out.height, step):
        d.line([(0, y), (out.width, y)], fill=(0, 255, 255), width=1)
        d.text((2, y + 2), str(y), fill=(255, 0, 0))
    return out


def _scale_polys(polys, k: float, size) -> list:
    w, h = size
    out = []
    for poly in polys or []:
        pts = [(min(max(float(p[0]) / k, 0), w - 1), min(max(float(p[1]) / k, 0), h - 1)) for p in poly if len(p) >= 2]
        if len(pts) >= 3:
            out.append(pts)
    return out


def _clean_pieces(raw: list, k: float, size) -> list[dict]:
    pieces, seen = [], set()
    for p in raw or []:
        name = "".join(ch for ch in str(p.get("piece", "")) if ch.isalnum() or ch in "_-")[:16] or p.get("code", "P")
        if not name[0].isalpha():
            name = "P" + name
        if name in seen:
            continue
        poly = _scale_polys([p.get("polygon") or []], k, size)
        if not poly:
            continue
        seen.add(name)
        code = p.get("code") if p.get("code") in CODES else "other"
        pieces.append({"piece": name, "code": code, "printable": bool(p.get("printable", code not in
                                                                                ("collar", "cuff", "hem"))),
                       "z": float(p.get("z", 10)), "polygon": poly[0]})
    return pieces


def regions(garment: np.ndarray, pieces: list[dict], occluders: list) -> dict[str, np.ndarray]:
    """Every garment pixel to one piece (the front-most AI outline holding it, else the nearest outline); the
    things in front taken out. -> piece -> 0/1 mask."""
    h, w = garment.shape
    g = garment > 0.5
    for poly in occluders:
        g &= polygon_mask(poly, (w, h), aa=False) == 0
    label = np.full((h, w), -1, np.int32)
    order = sorted(range(len(pieces)), key=lambda i: pieces[i]["z"])
    for i in order:
        m = polygon_mask(pieces[i]["polygon"], (w, h), aa=False) > 0
        label[m & g] = i
    holes = g & (label < 0)
    if holes.any() and (label >= 0).any():
        src = (label < 0).astype(np.uint8)
        _, lab = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(label >= 0)
        lut = np.zeros(lab.max() + 1, np.int64)
        lut[lab[ys, xs]] = np.arange(len(ys))
        hy, hx = np.nonzero(holes)
        near = lut[lab[hy, hx]]
        label[hy, hx] = label[ys[near], xs[near]]
    out = {}
    for i, p in enumerate(pieces):
        m = (label == i).astype(np.uint8)
        out[p["piece"]] = m
    return out


JOIN_SHARE = 0.08  # a part this big (of the piece) is a real part of it, cut off by something in front
JOIN_SLACK = 0.15  # the bridge: px whose way from one part to the other is at most this much longer than the gap
JOIN_SKIP = ("collar", "hood", "hem", "pocket")  # never bridged over: the neck opening is not a gap


def join_parts(mask: np.ndarray, lab: np.ndarray, skip_labels=()) -> np.ndarray:
    """A piece cut into big parts by something in front of it (a forearm across the body splits the front into its
    chest and its belly, a hand over a sleeve splits upper arm and forearm: rounds 14, 17) as ONE region for its
    shape (outline, mesh, grid): each part joined to the biggest over the gap between them - the px whose distance to
    one part plus the other's is within the gap (+ slack), inside the garment's closed silhouette, not a band.
    outline_of kept the biggest part only, so the rest printed nothing (coverage 0.55). The mask stays the px."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 2:
        return m
    tot = float(st[1:, cv2.CC_STAT_AREA].sum())
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= JOIN_SHARE * tot]
    if len(big) < 2:
        return m
    big.sort(key=lambda i: -st[i, cv2.CC_STAT_AREA])
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
    lab = np.asarray(lab)
    garment = cv2.morphologyEx((lab > 0).astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    skip = np.isin(lab, list(skip_labels))
    out = (cc == big[0]).astype(np.uint8)
    for i in big[1:]:
        b = (cc == i).astype(np.uint8)
        da = cv2.distanceTransform(1 - out, cv2.DIST_L2, 5)
        db = cv2.distanceTransform(1 - b, cv2.DIST_L2, 5)
        gap = float(da[b > 0].min())
        # over the garment's closed silhouette, or over what is not garment inside the two parts' hull: a bare
        # forearm thicker than the closing (round 22: ~110 px of skin, the 61 px closing left it open, nothing joined)
        hull = np.zeros(m.shape, np.uint8)
        pts = cv2.findNonZero(out | b)
        cv2.fillPoly(hull, [cv2.convexHull(pts)], 1)
        allowed = (garment | ((hull > 0) & (lab == 0))) & ~skip
        bridge = (da + db <= gap * (1 + JOIN_SLACK) + 4) & allowed
        # the whole not-garment patch inside the hull that touches both parts (the forearm's full width, not only
        # its narrowest crossing: a notch left the side seam pinned 40 px inside the body); the neck opening touches
        # one part only
        free = ((hull > 0) & (lab == 0) & ~skip & ((out | b) == 0)).astype(np.uint8)
        nf, fc = cv2.connectedComponents(free, connectivity=4)
        if nf > 1:
            k3 = np.ones((3, 3), np.uint8)
            ta = set(np.unique(fc[cv2.dilate(out, k3) > 0])) - {0}
            tb = set(np.unique(fc[cv2.dilate(b, k3) > 0])) - {0}
            both = sorted(ta & tb)
            if both:
                bridge |= np.isin(fc, both)
        out = out | b | bridge.astype(np.uint8)
    return out | m


PIECE_MIN = 0.0008  # share of the photo: a smaller painted piece is a stray patch, not a piece
BAND_MIN = 0.0002  # a rib band is a thin strip: da6b54's whole collar (600x804 photo) is 411 px, 0.00085 of it


def piece_min_area(piece: str, w: int, h: int) -> float:
    band = piece.startswith(("collar", "cuff", "hem"))
    return (BAND_MIN if band else PIECE_MIN) * w * h


def outline_of(mask: np.ndarray, min_area: float) -> list | None:
    """The outline (photo px) of a region's main part (parts under a tenth of it dropped), or None if too small."""
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1 or stats[1:, cv2.CC_STAT_AREA].max() < min_area:
        # a thin rib band (da6b54's collar, 3-5 px wide on a small photo: 411 px, 225 after the opening) breaks up
        # under the opening and was dropped from the template: the painted px themselves, when big enough
        m = (mask > 0).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < min_area:
        return None
    part = (labels == big).astype(np.uint8)
    contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.2, True).reshape(-1, 2)
    return [(float(x), float(y)) for x, y in c] if len(c) >= 3 else None


def shared_ends(a: np.ndarray, b: np.ndarray) -> list | None:
    """The two ends of the border regions `a` and `b` share (the farthest apart touching pixels)."""
    touch = cv2.dilate(a, np.ones((5, 5), np.uint8)) & b
    ys, xs = np.nonzero(touch)
    if len(xs) < 8:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    proj = (pts - c) @ vt[0]
    return [pts[np.argmin(proj)].tolist(), pts[np.argmax(proj)].tolist()]


# the best of scripts/aop_experiments.py (2026-11-30, 5 photos, jobs/aop/_experiments): the outline by GrabCut on
# the photo as uploaded in a +-24 px band (its garment tells from the wall far better than the white one, and the
# image model's white garment is up to 10 px slimmer), smoothed, grown 1 px over the blended edge; the template
# renders on the original; light = the white photo's folds x the photo's own fine texture (score -10 -> ~60)
# white only (the person, 2026-12-02): after normalising, the white photo is the template - the map is painted and fitted
# on it and the mockup renders on it (the image model redraws the garment: on the original the map sat off the white one)
AUTO_OPTS = {"guide": "white", "edge": "grabcut", "edge_band": 24, "smooth": 2.0, "grow": 1,
             "snap": [12, 6, 3], "geometry": "white", "shading": "white", "paint_on": "white",
             "skin_trust_map": 3, "seam_fit": {"smooth": 10}}
# paint_on white (the person, 2026-12-03, again): after step 1 ONLY the white photo counts - the map is painted, fitted,
# checked and fixed on it. (2026-12-02 it was painted on the original: better against the gold maps, which are drawn
# on the original, but then the map sits 10-20 px off the white garment the mockup is lit from.)
# seam_fit: panel / panel seams a smooth curve, not stepping along the folds (jagged b9b8 127 -> 0)  # skin-coloured shaded cloth GrabCut finds stays where the map (shrunk 3 px)
# says garment: gold 14,502 -> 13,394 offline, only the white tee by the arm changed (2026-12-01)
# the outline is built a few ways and the best by fullprint/quality.py is kept (~2 s each, no AI). The snap is
# always on: the metric (silhouette only) preferred the unsnapped map, whose hands were staircases and panel
# borders off - what a person sees first
MARGIN = 2.0
CANDIDATES = {
    "snap": {},
    "snap_band16": {"edge_band": 16},
}


class Auto:
    """Runs the automatic build on a Service's template (`svc` = fullprint.service.Service)."""

    def _prompt(self, part: str, kind: str | None = None) -> str:
        """The part's base prompt (a print kind's own when it has one: a cap is no garment of panels F / B / L / R)
        plus the rows of the prompt-rules page (prompt_rules.py)."""
        from fullprint.layers import PAINT_PROMPTS
        from fullprint.steps.normalize import NORMALIZE_PROMPT, PROMPTS
        base = {"white": PROMPTS.get(kind, NORMALIZE_PROMPT), "split": PAINT_PROMPTS.get(kind, PAINT_PROMPT)}[part]
        if kind in PROMPTS or kind in PAINT_PROMPTS:  # the page's rows speak of shirt panels (F42, sleeves, hem)
            return base
        return base + prompt_rules.suffix(getattr(self.svc, "root", None), part)

    def __init__(self, svc, client, log=None, whiten: bool = True):
        self.svc, self.client, self.whiten = svc, client, whiten
        self.steps: list[dict] = []
        self.log = log or (lambda step: None)

    def _step(self, name: str, t0: float, **info) -> None:
        rec = {"step": name, "ms": round((time.perf_counter() - t0) * 1000), **info}
        self.steps.append(rec)
        self.log(rec)

    def _ask(self, images, prompt, schema):
        n = len(self.client.usage)
        data = self.client.vision_json(images, prompt, schema)
        cost = sum((r.get("cost_usd") or 0) for r in self.client.usage[n:])
        return data, cost

    def run(self, template_id: str, review_rounds: int = 0, publish: bool = True, method: str = "paint") -> dict:
        if method == "paint":
            return self.run_paint(template_id, publish, whiten=self.whiten)
        return self.run_outline(template_id, review_rounds, publish)

    def run_white(self, template_id: str) -> dict:
        """Step 1 alone: the image model turns the garment into plain white fabric, checked to line up with the
        photo (white.png; the photo as uploaded kept as original.png). Step 2 (run_paint, reuse_white) builds on it."""
        from fullprint.steps.normalize import NormalizeError, normalize
        svc = self.svc
        t, d = svc._load(template_id)
        if not (d / "original.png").is_file():
            svc.read_image(t.image, d).convert("RGB").save(d / "original.png")
        photo = svc.read_image("original.png", d).convert("RGB")
        t0 = time.perf_counter()
        n = len(self.client.usage)
        try:
            white, info = normalize(self.client, photo, prompt=self._prompt("white", t.printKind))
        except NormalizeError as exc:
            raise ValueError(f"the white version never lined up with the photo: {exc}"[:300]) from None
        white.convert("RGB").save(d / "white.png")
        cost = sum((r.get("cost_usd") or 0) for r in self.client.usage[n:])
        self._step("normalize", t0, cost_usd=cost, attempts=len(info.get("attempts", [])))
        return {"white": "white.png", "attempts": info.get("attempts", []), "cost_usd": cost}

    def run_paint(self, template_id: str, publish: bool = True, whiten: bool = True, opts: dict | None = None,
                  candidates: dict | None = None) -> dict:
        """1. normalize: the image model turns the garment into plain white fabric (prints gone, folds kept),
        checked to line up with the photo (fullprint/steps/normalize.py); the white photo becomes the template's
        photo, the original is kept as original.png. 2. paint: it repaints the white photo as a flat-colour map of
        the panels; fullprint/layers.py turns it into pixel-exact layers. Then pieces, meshes, seams, light,
        publish. `opts`: layers.build's, plus geometry = white (the template renders on the white photo) | original
        (on the photo as uploaded: its real outline, hands and backdrop; the white photo only lends its light),
        shading = white | original."""
        svc = self.svc
        opts = dict(AUTO_OPTS if opts is None else opts)
        geometry, shading = opts.pop("geometry", "white"), opts.pop("shading", "white")
        paint_on = opts.pop("paint_on", "white")  # original: the map is painted on the photo as uploaded (the
        # white photo's garment is moved / slimmed by the image model: panel borders came out 15-20 px off)
        reuse_paint = bool(opts.pop("reuse_paint", False))  # keep the saved panel map (paint.png): build again only
        reuse_white = bool(opts.pop("reuse_white", False))  # keep step 1's white photo (no new normalise call)
        repaint = int(opts.pop("repaint_borders", 0) or 0)  # > 0: at most this many zoomed border tiles repainted
        # by the image model after the build (pixels.repaint_borders; one call each). Off by default until measured
        t, d = svc._load(template_id)
        if not (d / "original.png").is_file():  # a rebuild starts again from the photo as uploaded
            svc.read_image(t.image, d).convert("RGB").save(d / "original.png")
        photo = svc.read_image("original.png", d).convert("RGB")
        original = np.asarray(photo)
        if whiten and reuse_white and (d / "white.png").is_file():
            photo = Image.open(d / "white.png").convert("RGB")
            if geometry == "white":
                photo.save(d / t.image)
            else:
                Image.fromarray(original).resize(photo.size, Image.LANCZOS).save(d / t.image)
            svc.update_template(template_id, {})
            self._step("normalize", time.perf_counter(), reused=True)
        elif whiten:
            from fullprint.steps.normalize import NormalizeError, normalize
            t0 = time.perf_counter()
            n = len(self.client.usage)
            try:
                white, info = normalize(self.client, photo, prompt=self._prompt("white", t.printKind))
            except NormalizeError as exc:
                raise ValueError(f"the white version never lined up with the photo: {exc}"[:300]) from None
            cost = sum((r.get("cost_usd") or 0) for r in self.client.usage[n:])
            photo = white.convert("RGB")
            photo.save(d / "white.png")
            if geometry == "white":
                photo.save(d / t.image)  # the template renders on the white garment
            else:  # on the original, at the white photo's size (the label map's)
                Image.fromarray(original).resize(photo.size, Image.LANCZOS).save(d / t.image)
            svc.update_template(template_id, {})  # re-read the photo
            self._step("normalize", t0, cost_usd=cost, attempts=len(info.get("attempts", [])))
        white_a = np.asarray(photo) if whiten else None
        on_original = paint_on == "original" and whiten  # map painted and built on the photo as uploaded
        if on_original:
            photo = Image.fromarray(original).resize(photo.size, Image.LANCZOS)
        rgb = np.asarray(photo)
        t0 = time.perf_counter()
        if reuse_paint and (d / "paint.png").is_file():  # rebuild from the saved map: no image call (a harness change)
            painted = Image.open(d / "paint.png").convert("RGB").resize(photo.size, Image.NEAREST)
            self._step("paint", t0, reused=True)
        else:
            n = len(self.client.usage)
            painted = self.client.edit_image(photo, self._prompt("split", t.printKind))
            cost = sum((r.get("cost_usd") or 0) for r in self.client.usage[n:])
            painted.convert("RGB").save(d / "paint.png")
            self._step("paint", t0, cost_usd=cost)
        t0 = time.perf_counter()
        painted_a = np.asarray(painted.convert("RGB"))
        if candidates is None:
            candidates = CANDIDATES if (geometry != "white" or on_original) and whiten else {"default": {}}
        res, scores, best = None, {}, None
        fit_on = rgb if geometry == "white" and whiten and not on_original else original  # the photo the map's edges are fitted to
        for name, extra in candidates.items():
            r = build_layers(rgb, painted_a, original=fit_on, opts={**opts, **extra},
                             white=white_a if rgb is not white_a else None)
            if len(candidates) == 1:
                res, best = r, name
                break
            m, _ = quality.measure_template(fit_on, r["labels"], r["garment"])
            scores[name] = m
            margin = 0 if best is None else MARGIN  # the first (plain) one wins unless another is clearly better:
            # the metric does not see everything (an unmixed edge left a light ring round a fist for +0.2 points)
            if "score" in m and (best is None or m["score"] > scores[best].get("score", -1e9) + margin):
                res, best = r, name
        res = res or r
        self.check = {"chosen": best, "candidates": scores}
        if not res["pieces"]:
            raise ValueError("the painted map shows no garment panel")
        if repaint > 0:
            from fullprint.pixels import repaint_borders
            t1 = time.perf_counter()
            n = len(self.client.usage)
            res["labels"], info = repaint_borders(self.client, res["labels"], rgb, max_tiles=repaint,
                                                       rules=prompt_rules.suffix(getattr(svc, "root", None), "split"))
            self._step("repaint_borders", t1, cost_usd=sum((r.get("cost_usd") or 0) for r in self.client.usage[n:]),
                       **info)
        on, light = (white_a if geometry == "white" and whiten else rgb), "image"  # cut-outs, light: the template's photo
        if geometry != "white" and whiten:
            on = np.asarray(svc.read_image(t.image, d).convert("RGB"))
            Image.fromarray((res["garment_white"] * 255 + 0.5).astype(np.uint8)).save(d / "garment_white.png")
            light = {"white": "white", "mix": "mix"}.get(shading, "image")
        return self.from_labels(template_id, res["labels"], res["garment"], on, publish, t0=t0, shading=light)

    def from_labels(self, template_id: str, lab: np.ndarray, garment: np.ndarray, rgb: np.ndarray,
                    publish: bool = True, t0: float | None = None, shading: str = "image",
                    smooth: bool = True, keep: np.ndarray | None = None) -> dict:
        """Everything after the panel map: the label map (labels.png, 0 = not garment, 1 + index in NAMES), the
        garment (garment.png), the cut-outs, then one piece per panel whose mask is the label map's own pixels
        (mask-<piece>.png: pixel-exact, a person can paint it) and whose mesh follows its outline, seams, light,
        publish. Used by the automatic build and by a hand-painted label map (PUT /templates/{id}/labels)."""
        svc = self.svc
        t0 = time.perf_counter() if t0 is None else t0
        t, d = svc._load(template_id)
        pieces = pieces_of(lab)
        if not pieces:
            raise ValueError("the label map shows no garment panel")
        # harness: piece / piece seams never leave here ragged (steps and teeth from the image model, drags, seam
        # snaps); the outline first put where the photo's colour changes (pixels.snap_outline). Off for a map a person painted
        from fullprint.pixels import harness
        smoothed = harness(lab, rgb) if smooth else lab
        built = smoothed  # what the harness alone makes of this map (hand changes NOT kept: see BUILT below)
        if smooth and keep is not None:  # hand changes since the last build stay as they were drawn (pixels.hand_zone)
            smoothed = np.where(keep, lab, smoothed)
        seams_smoothed = int((smoothed != lab).sum())
        if seams_smoothed:  # the garment's alpha follows the moved outline
            garment = garment.copy()
            garment[(smoothed > 0) & (lab == 0)] = 1.0
            garment[(smoothed == 0) & (lab > 0)] = 0.0
        lab = smoothed
        Image.fromarray(lab.clip(0, 255).astype(np.uint8)).save(d / "labels.png")
        if smooth:  # what the harness alone made: the next labels_apply keeps whatever differs from it (hand_zone).
            # Saved with the kept hand changes in it, a hand edit counted as "built" after one apply and the next
            # apply snapped it back to the image model's line (agent_feedback a24e243110, gen0029 armhole)
            from fullprint.pixels import BUILT
            Image.fromarray(built.clip(0, 255).astype(np.uint8)).save(d / BUILT)
        Image.fromarray((garment * 255 + 0.5).astype(np.uint8)).save(d / "garment.png")
        (d / "layers").mkdir(exist_ok=True)
        for f in (d / "layers").glob("*.png"):
            f.unlink()
        wf = d / "white.png"  # after normalising, the layers are cut from the white garment
        if wf.is_file():
            rgb = np.asarray(Image.open(wf).convert("RGB").resize(lab.shape[::-1], Image.LANCZOS))
        for name, rgba in cutouts(rgb, lab, garment).items():
            Image.fromarray(rgba, "RGBA").save(d / "layers" / f"{name}.png")
        Image.fromarray(overlay(rgb, lab, garment)).save(d / "layers" / "overlay.png")
        check = getattr(self, "check", None) or {}
        self._step("layers", t0, panels=[p["piece"] for p in pieces], garment_px=int((garment > 0.5).sum()),
                   chosen=check.get("chosen"),
                   quality={k: {m: v.get(m) for m in ("score", "fringe", "uncovered", "bleed", "jagged")}
                            for k, v in (check.get("candidates") or {}).items()})
        self.check = None
        t0 = time.perf_counter()
        for layer in list(t.layers):  # a rebuild starts clean
            svc.delete_piece(template_id, layer.piece)
        for f in d.glob("mask-*.png"):
            f.unlink()
        svc.update_template(template_id, {})
        t, _ = svc._load(template_id)
        t.colorRegionMask = Png(png="garment.png")
        (d / "template.json").write_text(t.model_dump_json(exclude_none=True))
        h, w = lab.shape
        # a piece's shape (outline, mesh, seams, grid) looks across a thin thing in front (a necklace): geo; its mask
        # (what is printed, mask-<piece>.png) is the painted px, so the chain stays over the print like an arm
        from fullprint.pixels import bridge_labels
        geo = bridge_labels(lab)
        regions_, painted = {}, {}
        for p in split_cuffs(geo, pieces):
            regions_[p["piece"]] = (p.get("mask") if p.get("mask") is not None else geo == p["label"]).astype(np.uint8)
            painted[p["piece"]] = regions_[p["piece"]] & (lab == p["label"]).astype(np.uint8)
            regions_[p["piece"] + ":meta"] = p
        from fullprint.layers import NAMES
        skip = [NAMES.index(s) + 1 for s in JOIN_SKIP if s in NAMES]
        for pc in ("F", "B", "L", "R"):  # a body / sleeve cut in two by an arm or a hand in front: one shape
            if pc in regions_:
                regions_[pc] = join_parts(regions_[pc], geo, skip)
        front = regions_.get("F")
        if front is not None and front.any():
            xs = np.nonzero(front.any(0))[0]
            svc.update_template(template_id, {"pxPerUnit": round(float(xs.max() - xs.min()) / FRONT_WIDTH_CM, 3)})
        density = float(max(14, round(min(w, h) / 45)))
        added, dropped = [], []
        metas = [v for k, v in regions_.items() if k.endswith(":meta")]
        for p in sorted(metas, key=lambda q: q["z"]):
            poly = outline_of(regions_[p["piece"]], piece_min_area(p["piece"], w, h))
            if poly is None:
                dropped.append(p["piece"])
                continue
            svc.add_piece(template_id, {"piece": p["piece"], "code": p["code"], "printable": p["printable"],
                                        "z": p["z"], "polygon": poly, "density": density})
            added.append(p["piece"])
        t, _ = svc._load(template_id)  # the masks: the painted pixels themselves, not the outline polygon
        for layer in t.layers:
            m = painted.get(layer.piece)
            if m is not None:
                Image.fromarray(m * 255).save(d / f"mask-{layer.piece}.png")
                layer.mask = Png(png=f"mask-{layer.piece}.png")
        (d / "template.json").write_text(t.model_dump_json(exclude_none=True))
        svc.update_template(template_id, {})
        self._step("pieces", t0, added=added, dropped=dropped, density=density)
        t0 = time.perf_counter()
        printable = [p["piece"] for p in metas if p["printable"] and p["piece"] in added and p["piece"] != "pocket"
                     and not p["piece"].startswith(("collar", "cuff", "hem"))]  # ribs: their own design, no seam
        linked, skipped = [], []
        for i, a in enumerate(printable):
            for b in printable[i + 1:]:
                ends = shared_ends(regions_[a], regions_[b])
                if ends is None:
                    continue
                try:
                    svc.link_seam(template_id, a, b, tol=0.6 * density, between=ends)
                    linked.append(f"{a}-{b}")
                except Exception as exc:  # noqa: BLE001 - reported, not fatal
                    skipped.append(f"{a}-{b}: {getattr(exc, 'message', exc)}")
        self._step("seams", t0, linked=linked, skipped=skipped)
        t0 = time.perf_counter()  # each tube piece's flat print laid along its centre line (fullprint/surface.py)
        from fullprint.surface import unwrap_template
        t, _ = svc._load(template_id)
        fm = regions_.get("F")
        if fm is not None and fm.any():
            ys_, xs_ = np.nonzero(fm)
            anchor = (float(xs_.mean()), float(ys_.min()))
        else:
            anchor = (w / 2, 0.0)
        bent = unwrap_template(t, {k: v for k, v in regions_.items() if not k.endswith(":meta")}, anchor)
        if bent:
            (d / "template.json").write_text(t.model_dump_json(exclude_none=True))
            svc.update_template(template_id, {})
        self._step("surface", t0, pieces=bent)
        t0 = time.perf_counter()
        svc.extract_shading(template_id, source=shading)
        report = svc.update_template(template_id, {"displacement": round(max(w, h) / 600, 2)})
        self._step("light", t0, source=shading)
        if publish:
            t0 = time.perf_counter()
            pub = svc.publish(template_id, "auto build")
            self._step("publish", t0, version=pub["version"])
        total = sum(s.get("cost_usd") or 0 for s in self.steps)
        return {**report, "seams_smoothed_px": seams_smoothed,
                "auto": {"steps": self.steps, "cost_usd": round(total, 4), "ms": sum(s["ms"] for s in self.steps)}}

    def run_outline(self, template_id: str, review_rounds: int = 1, publish: bool = True) -> dict:
        svc = self.svc
        t, d = svc._load(template_id)
        photo = svc.read_image(t.image, d).convert("RGB")
        small, k = _small(photo)
        t0 = time.perf_counter()
        look, cost = self._ask([small, _gridded(small)], LOOK_PROMPT.format(w=small.width, h=small.height),
                               LOOK_SCHEMA)
        pieces = _clean_pieces(look.get("pieces"), k, photo.size)
        occluders = _scale_polys(look.get("occluders"), k, photo.size)
        self._step("look", t0, cost_usd=cost, garment=look.get("garment"), colour=look.get("colour"),
                   pieces=[p["piece"] for p in pieces], occluders=len(occluders), notes=look.get("notes"))
        if not pieces:
            raise ValueError("the AI found no garment piece in the photo")
        seams = [(s["a"], s["b"]) for s in look.get("seams") or [] if s.get("a") and s.get("b")]
        box = look.get("garment_box") or []
        rect = None
        if len(box) == 4:
            x0, y0, x1, y1 = (float(v) / k for v in box)
            pad = 0.03 * max(photo.size)
            rect = [x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad]
        report = self._build(template_id, pieces, occluders, seams, rect)
        for rnd in range(review_rounds):
            t0 = time.perf_counter()
            masks = Image.open(io.BytesIO(svc.preview(template_id, "masks", LOOK_SIZE)))
            checker = Image.open(io.BytesIO(svc.preview(template_id, "checker", LOOK_SIZE)))
            listing = "; ".join(f"{p['piece']} ({p['code']}, printable={p['printable']}, z={p['z']:g}, "
                                f"{[[round(x * k), round(y * k)] for x, y in p['polygon'][::max(len(p['polygon']) // 24, 1)]]})"
                                for p in pieces)
            review, cost = self._ask([small, masks, checker], REVIEW_PROMPT.format(w=small.width, h=small.height,
                                                                                   pieces=listing), REVIEW_SCHEMA)
            fixed = _clean_pieces(review.get("pieces"), k, photo.size)
            self._step(f"review {rnd + 1}", t0, cost_usd=cost, score=review.get("score"),
                       problems=review.get("problems"), rebuilt=bool(fixed) and (review.get("score") or 0) < 8)
            if (review.get("score") or 0) >= 8 or not fixed:
                break
            pieces = fixed
            occluders = _scale_polys(review.get("occluders"), k, photo.size) or occluders
            report = self._build(template_id, pieces, occluders, seams, rect)
        if publish:
            t0 = time.perf_counter()
            pub = svc.publish(template_id, "auto build")
            self._step("publish", t0, version=pub["version"])
        total = sum(s.get("cost_usd") or 0 for s in self.steps)
        return {**report, "auto": {"steps": self.steps, "cost_usd": round(total, 4),
                                   "ms": sum(s["ms"] for s in self.steps)}}

    def _build(self, template_id: str, pieces: list[dict], occluders: list, seams: list, rect) -> dict:
        svc = self.svc
        t0 = time.perf_counter()
        svc.segment(template_id, rect=rect, seeds=[p["polygon"] for p in pieces])
        t, d = svc._load(template_id)
        rgb = np.asarray(svc.read_image(t.image, d).convert("RGB"))
        h, w = rgb.shape[:2]
        garment = np.asarray(svc.read_image(t.colorRegionMask.png, d).convert("L").resize((w, h)), np.float32) / 255
        front = occluder_mask(rgb, occluders)  # only what is really in front (skin, a chain), not the AI's whole shape
        if front.any():
            garment = np.minimum(garment, 1 - cv2.GaussianBlur(front.astype(np.float32), (0, 0), 0.6))
            Image.fromarray((garment * 255 + 0.5).astype(np.uint8)).save(d / t.colorRegionMask.png)
            svc.update_template(template_id, {})  # re-read
        self._step("segment", t0, garment_px=int((garment > 0.5).sum()), in_front_px=int(front.sum()))
        t0 = time.perf_counter()
        for layer in list(t.layers):  # a rebuild starts clean
            svc.delete_piece(template_id, layer.piece)
        reg = regions(garment, pieces, [])
        front = reg.get("F")
        if front is not None and front.any():
            xs = np.nonzero(front.any(0))[0]
            svc.update_template(template_id, {"pxPerUnit": round(float(xs.max() - xs.min()) / FRONT_WIDTH_CM, 3)})
        density = float(max(14, round(min(w, h) / 45)))
        added, dropped = [], []
        for p in sorted(pieces, key=lambda q: q["z"]):
            poly = outline_of(reg[p["piece"]], piece_min_area(p["piece"], w, h))
            if poly is None:
                dropped.append(p["piece"])
                continue
            svc.add_piece(template_id, {"piece": p["piece"], "code": p["code"], "printable": p["printable"],
                                        "z": p["z"], "polygon": poly, "density": density})
            added.append(p["piece"])
        self._step("pieces", t0, added=added, dropped=dropped, density=density)
        t0 = time.perf_counter()
        printable = {p["piece"] for p in pieces if p["printable"] and p["piece"] in added}
        pairs = [(a, b) for a, b in seams if a in printable and b in printable]
        if not pairs:  # body - sleeve pairs that touch
            bodies = [p for p in printable if p.startswith(("F", "B"))]
            pairs = [(a, b) for a in bodies for b in printable if b not in bodies]
        linked, skipped = [], []
        for a, b in pairs:
            ends = shared_ends(reg[a], reg[b])
            if ends is None:
                skipped.append(f"{a}-{b}")
                continue
            try:
                svc.link_seam(template_id, a, b, tol=0.6 * density, between=ends)
                linked.append(f"{a}-{b}")
            except Exception as exc:  # noqa: BLE001 - a seam that does not link is reported, not fatal
                skipped.append(f"{a}-{b}: {getattr(exc, 'message', exc)}")
        self._step("seams", t0, linked=linked, skipped=skipped)
        t0 = time.perf_counter()
        svc.extract_shading(template_id)
        report = svc.update_template(template_id, {"displacement": round(max(w, h) / 600, 2)})
        self._step("light", t0)
        return report
