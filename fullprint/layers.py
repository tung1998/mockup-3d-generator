"""Step 1, piece layers from a painted map: an image model repaints the photo as a flat-colour map of the
garment's sewn panels (one colour per panel, everything else black); this module turns that map into pixel-exact
layers of the photo.

1. classify   each pixel of the map to the nearest palette colour (far from all of them: unknown).
2. align      the map's garment silhouette onto the photo's (an image model shifts / scales its output a little):
              an affine found by ECC on the two blurred silhouettes.
3. garment    the photo's own garment edge: GrabCut seeded by the aligned map (deep inside: garment; well outside:
              background; the band between: the photo's colours decide), skin out.
4. assign     every garment pixel gets the panel of the map under it, else of the nearest map pixel, so the panels
              tile the garment exactly.
5. seams      every border between two panels is moved onto the seam line of the photo (the darkest / strongest
              thin ridge within a few px), by a per-row / per-column minimum-cost path in a narrow band.
6. layers     one RGBA cut-out of the photo per panel, plus an overlay of the outlines (to check it)."""
import cv2
import numpy as np

from fullprint.segment import skin

PALETTE = {  # panel -> (code, printable, z, rgb); every panel takes a design (ribs too: a printed collar / cuff / hem)
    "F": ("F", True, 10, (255, 0, 0)),
    "B": ("B", True, 5, (255, 128, 0)),
    "L": ("L", True, 20, (0, 255, 0)),
    "R": ("R", True, 20, (0, 0, 255)),
    "collar": ("collar", True, 30, (255, 255, 0)),
    "cuff": ("cuff", True, 30, (255, 0, 255)),
    "hem": ("hem", True, 30, (0, 255, 255)),
    "hood": ("hood", True, 8, (128, 0, 255)),
    "pocket": ("pocket", True, 25, (255, 255, 255)),
    # a cap (print template "cap"): appended, so the codes of the garment panels in saved labels.png stay as they are
    "crown": ("crown", True, 10, (128, 64, 0)),
    "brim": ("brim", True, 20, (0, 128, 128)),
    "brimunder": ("brimunder", True, 15, (128, 128, 128)),
}
NAMES = list(PALETTE)
BLACK_MAX = 70      # a map pixel this dark is "not garment"
MATCH_MAX = 110     # farther than this from every palette colour: unknown

PAINT_PROMPT = """Turn this photo into a flat-colour SEGMENTATION MAP of the garment's sewn panels. Keep the exact same image size, framing, pose and every outline exactly where it is in the photo - this map will be laid over this photo pixel for pixel.
Paint each visible panel of the garment as ONE solid flat colour, no shading, no texture, no outlines, no gradients:
- front body panel (the body seen from the front): pure red #FF0000
- back body panel (the body seen from behind; in a front view only where it shows, e.g. inside the neckline): orange #FF8000
- the wearer's LEFT sleeve: pure green #00FF00 (on the VIEWER'S RIGHT when the photo shows the front, on the VIEWER'S LEFT when it shows the back)
- the wearer's RIGHT sleeve: pure blue #0000FF (on the VIEWER'S LEFT when the photo shows the front, on the VIEWER'S RIGHT when it shows the back)
In a side or 3/4 view the front and back body panels meet at the side seam: paint each side of it in its own colour.
- neck rib / collar band: yellow #FFFF00
- sleeve cuffs (rib bands at the wrist): magenta #FF00FF
- bottom hem rib band: cyan #00FFFF
- hood: purple #8000FF
- front pocket (kangaroo pocket): white #FFFFFF
Panel borders must lie exactly on the real seam lines (shoulder / armhole seams, the rib band seams, the pocket stitching). A sleeve hem that is just folded fabric belongs to the sleeve.
Everything that is not the garment - skin, arms, hands, hair, face, necklace, trousers, background - is solid black #000000. Where an arm or hand is in front of the garment, paint the arm black."""


CAP_PAINT_PROMPT = """Turn this photo into a flat-colour SEGMENTATION MAP of the cap's printed panels. Keep the exact same image size, framing and every outline exactly where it is in the photo - this map will be laid over this photo pixel for pixel.
Paint each visible panel of the cap as ONE solid flat colour, no shading, no texture, no outlines, no gradients:
- the front crown panel (the tall printed panel above the brim, from the brim's seam up to the top button, between its two side seams): brown #804000
- the top of the brim (the visor's upper face): teal #008080
- the underside of the brim (only where it shows): grey #808080
The panel borders must lie exactly on the real seams: the crown panel stops where it is sewn to the brim and at the seams to the side panels.
Everything that is not one of these printed panels - the mesh side and back panels, the top button, the strap, the sweatband, hair, skin, hands, the background - is solid black #000000."""

PAINT_PROMPTS = {"cap": CAP_PAINT_PROMPT}  # print kind -> its own panel-map prompt (else PAINT_PROMPT)


def classify(painted: np.ndarray) -> np.ndarray:
    """(h, w) int: -1 unknown, 0 not garment, 1 + index in NAMES."""
    p = painted.astype(np.float32)
    pal = np.array([PALETTE[n][3] for n in NAMES], np.float32)
    d = np.linalg.norm(p[:, :, None, :] - pal[None, None], axis=-1)
    best = np.argmin(d, -1)
    lab = np.where(d.min(-1) <= MATCH_MAX, best + 1, -1).astype(np.int32)
    lab[p.max(-1) <= BLACK_MAX] = 0
    return lab


def clean(lab: np.ndarray, min_frac: float = 0.0015) -> np.ndarray:
    """Specks and anti-aliased rims away: a 5 px mode filter, then the parts of a panel under `min_frac` of the
    image join their surroundings."""
    h, w = lab.shape
    out = lab.copy()
    k = np.ones((5, 5), np.float32)
    votes = np.stack([cv2.filter2D((lab == v).astype(np.float32), -1, k) for v in range(len(NAMES) + 1)], -1)
    known = lab >= 0
    out = np.where(known | (votes.max(-1) > 0), np.argmax(votes, -1), -1).astype(np.int32)
    for v in range(1, len(NAMES) + 1):
        n, cc, stats, _ = cv2.connectedComponentsWithStats((out == v).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_frac * h * w:
                out[cc == i] = -1
    return _fill_unknown(out)


def _fill_unknown(lab: np.ndarray, where: np.ndarray | None = None) -> np.ndarray:
    """-1 pixels (or `where`) take the label of the nearest known pixel."""
    holes = (lab < 0) if where is None else where
    if not holes.any():
        return lab
    known = ~holes
    if not known.any():
        return lab
    _, idx = cv2.distanceTransformWithLabels(holes.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(known)
    lut = np.zeros(idx.max() + 1, np.int64)
    lut[idx[ys, xs]] = np.arange(len(ys))
    hy, hx = np.nonzero(holes)
    near = lut[idx[hy, hx]]
    out = lab.copy()
    out[hy, hx] = lab[ys[near], xs[near]]
    return out


def align(lab: np.ndarray, target: np.ndarray, iterations: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """The map warped (affine, ECC on the blurred silhouettes) so its garment lies on `target` (0..1);
    returns (warped labels, 2x3 matrix)."""
    src = cv2.GaussianBlur((lab > 0).astype(np.float32), (0, 0), 6)
    dst = cv2.GaussianBlur((target > 0.5).astype(np.float32), (0, 0), 6)
    m = np.eye(2, 3, dtype=np.float32)
    try:
        _, m = cv2.findTransformECC(dst, src, m, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, 1e-6), None, 5)
    except cv2.error:
        return lab, np.eye(2, 3, dtype=np.float32)
    h, w = lab.shape
    warped = cv2.warpAffine(lab.astype(np.float32), m, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                            borderValue=0).astype(np.int32)
    return warped, m


def guided_filter(guide: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """He et al.: `p` smoothed but keeping the edges of `guide` (float32 0..1)."""
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))  # noqa: E731
    mean_i, mean_p = box(guide), box(p)
    a = (box(guide * p) - mean_i * mean_p) / (box(guide * guide) - mean_i * mean_i + eps)
    b = mean_p - a * mean_i
    return box(a) * guide + box(b)


def garment_from_map(rgb: np.ndarray, lab: np.ndarray, radius: int | None = None) -> np.ndarray:
    """The garment's edge: the map's silhouette pulled onto the photo's own edge nearby (a guided filter: where
    the photo has a clear edge within `radius` px the mask follows it, where it has none - a light grey shirt on
    a light curtain - the map's line stays). Skin on the rim is cut. 0..1 float, soft 1 px edge."""
    h, w = lab.shape
    radius = radius or max(int(round(max(h, w) * 0.005)), 3)
    sil = (lab > 0).astype(np.float32)
    guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255
    acc = np.zeros((h, w), np.float32)
    for c in range(3):  # each LAB channel guides (a colour edge counts as much as a light one)
        acc += guided_filter(guide[..., c], sil, radius, 2e-4)
    fg = np.clip((acc / 3 - 0.5) * 2.5 + 0.5, 0, 1)
    inner = max(radius * 2, 4)
    core = cv2.erode((lab > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inner + 1,) * 2)) > 0
    sk = skin(rgb) & ~core
    fg[sk] = 0
    fg = np.maximum(fg, core.astype(np.float32))
    n, cc, stats, _ = cv2.connectedComponentsWithStats((fg > 0.5).astype(np.uint8), connectivity=8)
    if n > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        drop = 1 + np.nonzero(areas < areas.max() * 0.02)[0]
        fg[np.isin(cc, drop)] = 0
    return fg


def bright_lines(gray: np.ndarray) -> np.ndarray:
    """Bright thin-line strength (a Hessian ridge measure at 1-1.6 px): high on a metal chain, low on knit
    texture (short, flat streaks)."""
    g = gray.astype(np.float32) / 255
    out = np.zeros_like(g)
    for sigma in (1.0, 1.6):
        b = cv2.GaussianBlur(g, (0, 0), sigma)
        xx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3)
        yy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3)
        xy = cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3)
        t = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
        l1, l2 = (xx + yy + t) / 2, (xx + yy - t) / 2
        across = np.where(np.abs(l1) > np.abs(l2), l1, l2)
        along = np.where(np.abs(l1) > np.abs(l2), l2, l1)
        out = np.maximum(out, np.where(across < 0, -across - np.abs(along), 0) * sigma * sigma)
    return out


def thin_in_front(rgb: np.ndarray, garment: np.ndarray, skip: np.ndarray | None = None) -> np.ndarray:
    """Thin things lying on the garment (a necklace chain and its pendant): long bright lines inside it
    (hysteresis on the line strength: strong pixels, joined through weaker ones), grown 1 px. 0/1 uint8. Knit
    texture gives short weak streaks and stays garment; `skip` (the rib bands) is not searched."""
    h, w = garment.shape
    v = bright_lines(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    inside = cv2.erode((garment > 0.5).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if skip is not None:
        inside &= ~skip
    ref = float(np.percentile(v[inside], 99)) if inside.any() else 1.0
    weak = (v > ref * 1.15) & inside
    strong = (v > ref * 1.9) & inside
    n, cc, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(weak.astype(np.uint8), np.ones((3, 3), np.uint8)),
                                                       connectivity=8)
    out = np.zeros((h, w), np.uint8)
    min_len = max(h, w) * 0.06
    has_strong = np.zeros(n, bool)
    has_strong[np.unique(cc[strong])] = True
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        length = max(bw, bh)
        if has_strong[i] and length >= min_len and area / length < 10:
            out[cc == i] = 1
    if out.any():  # the pendant: the bright blob at the chain's lowest point
        ys, xs = np.nonzero(out)
        k = np.argmax(ys)
        r = int(max(h, w) * 0.012)
        y0, y1, x0, x1 = max(ys[k] - r, 0), min(ys[k] + 2 * r, h), max(xs[k] - r, 0), min(xs[k] + r, w)
        patch = v[y0:y1, x0:x1] > ref * 0.8
        out[y0:y1, x0:x1] |= cv2.morphologyEx(patch.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return cv2.dilate(out, np.ones((3, 3), np.uint8))


def ridge(rgb: np.ndarray) -> np.ndarray:
    """0..1 seam evidence: thin dark or light lines (stitching, the shadow of a seam allowance), a difference of
    Gaussians on luminance, plus the plain gradient."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    fine = cv2.GaussianBlur(g, (0, 0), 1.2)
    coarse = cv2.GaussianBlur(g, (0, 0), 4.0)
    line = np.abs(fine - coarse)
    grad = np.hypot(cv2.Sobel(fine, cv2.CV_32F, 1, 0), cv2.Sobel(fine, cv2.CV_32F, 0, 1))
    r = line / max(float(np.percentile(line, 99.5)), 1e-3) + 0.5 * grad / max(float(np.percentile(grad, 99.5)), 1e-3)
    return np.clip(r, 0, 1.5)


def refine_seams(lab: np.ndarray, garment: np.ndarray, rgb: np.ndarray, reach: int | None = None) -> np.ndarray:
    """Move every border between two panels onto the photo's seam line nearby: for each pair, inside the band
    `reach` px around their border, the pixels are re-split along the minimum-cost path (cost low on seam
    evidence) that runs along the border. Done per pair with a geodesic split: pixels closer (in cost-weighted
    distance) to panel A's side than to B's go to A."""
    h, w = lab.shape
    reach = reach or max(int(round(max(h, w) * 0.008)), 3)
    g = garment > 0.5
    r = ridge(rgb)
    cost = 1.0 / (0.05 + r)  # cheap to travel along a seam: the two sides' fronts meet on it
    out = lab.copy()
    k = np.ones((3, 3), np.uint8)
    labels = [v for v in range(1, len(NAMES) + 1) if (lab == v).any()]
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            ma, mb = (out == a).astype(np.uint8), (out == b).astype(np.uint8)
            border = cv2.dilate(ma, k) & mb
            if border.sum() < 10:
                continue
            kb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
            zone = (cv2.dilate(border, kb) > 0) & g & ((ma > 0) | (mb > 0))
            if zone.sum() < 20:
                continue
            seeds_a = (ma > 0) & ~zone
            seeds_b = (mb > 0) & ~zone
            # the outer rim of the zone on each side seeds a front; the cheaper front wins each pixel
            da = _geodesic(seeds_a, zone, cost)
            db = _geodesic(seeds_b, zone, cost)
            ys, xs = np.nonzero(zone)
            take_a = da[ys, xs] < db[ys, xs]
            out[ys, xs] = np.where(take_a, a, b)
    return out


def _geodesic(seeds: np.ndarray, zone: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Cost-weighted distance from `seeds` through `zone` (Dijkstra on the 8-grid, only inside zone's box)."""
    import heapq

    ys, xs = np.nonzero(zone)
    if not len(ys):
        return np.full(zone.shape, np.inf)
    y0, y1 = max(ys.min() - 2, 0), min(ys.max() + 3, zone.shape[0])
    x0, x1 = max(xs.min() - 2, 0), min(xs.max() + 3, zone.shape[1])
    z = zone[y0:y1, x0:x1]
    s = seeds[y0:y1, x0:x1]
    c = cost[y0:y1, x0:x1]
    hh, ww = z.shape
    dist = np.full((hh, ww), np.inf)
    heap = []
    # seeds touching the zone start at 0
    near = cv2.dilate(z.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    for y, x in zip(*np.nonzero(s & near)):
        dist[y, x] = 0.0
        heap.append((0.0, int(y), int(x)))
    heapq.heapify(heap)
    steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414),
             (1, 1, 1.414)]
    while heap:
        d, y, x = heapq.heappop(heap)
        if d > dist[y, x]:
            continue
        for dy, dx, step in steps:
            ny, nx = y + dy, x + dx
            if 0 <= ny < hh and 0 <= nx < ww and z[ny, nx]:
                nd = d + step * 0.5 * (c[y, x] + c[ny, nx])
                if nd < dist[ny, nx]:
                    dist[ny, nx] = nd
                    heapq.heappush(heap, (nd, ny, nx))
    full = np.full(zone.shape, np.inf)
    full[y0:y1, x0:x1] = dist
    return full


def close_gaps(lab: np.ndarray, rgb: np.ndarray, colour: np.ndarray | None = None, frac: float = 0.03) -> np.ndarray:
    """The image model leaves unpainted strips on dark creases (the fold between a sleeve and the body, 10-50 px):
    taken as backdrop they cut the garment in two and the render filled them with the wall's grey. Unpainted px
    that a closing of ~2x`frac` of the image bridges between panels take the nearest panel when their colour in
    `colour` (the original photo: a red sweatshirt's crease is still red; default `rgb`) is nearer the garment's
    than the backdrop's. Skin stays out (a hand); a real gap of wall between an arm and the body stays a gap."""
    h, w = lab.shape
    colour = rgb if colour is None else colour
    if colour.shape[:2] != (h, w):
        colour = cv2.resize(colour, (w, h), interpolation=cv2.INTER_AREA)
    r = max(int(round(max(h, w) * frac)), 2)
    sil = (lab > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    cand = (cv2.morphologyEx(sil, cv2.MORPH_CLOSE, k) > 0) & (lab <= 0) & ~skin(rgb) & ~skin(colour)
    if not cand.any():
        return lab
    c = cv2.cvtColor(cv2.medianBlur(colour, 5), cv2.COLOR_RGB2LAB).astype(np.float32)
    ring = (cv2.dilate(sil, k) > 0) & ~(cv2.dilate(sil, np.ones((7, 7), np.uint8)) > 0) & ~cand & ~skin(colour)
    core = cv2.erode(sil, np.ones((9, 9), np.uint8)) > 0
    if ring.sum() < 50 or core.sum() < 50:
        return lab
    # the garment's own range (lit to deep shade) against the backdrop's: nearest of a few garment tones
    g = c[core]
    tones = np.percentile(g, [10, 30, 50, 70, 90], axis=0)  # per channel: dark..light versions of the cloth
    wall = np.median(c[ring], 0)
    px = c[cand]
    d_g = np.min(np.linalg.norm(px[:, None, :] - tones[None], axis=2), 1)
    d_w = np.linalg.norm(px - wall, axis=1)
    keep = np.zeros_like(cand)
    keep[cand] = d_g < d_w
    keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    if not keep.any():
        return lab
    near = _fill_unknown(lab, where=lab <= 0)  # every unpainted px takes the nearest panel...
    return np.where(keep, near, lab)  # ...kept only in the strips


def soft_skin_edge(garment: np.ndarray, rgb: np.ndarray, band: int = 3) -> np.ndarray:
    """The garment's alpha where it meets skin (a hand in front): the few px across that border mix the two
    colours, and a hard cut left a ring of the old white fabric round the hand (jagged, white). Each px in the
    band gets the share of cloth in its colour: its projection between the skin's colour and the cloth's nearby
    (normalized convolution means, in LAB chroma), so the new colour blends into the hand as the photo's cloth did."""
    g = garment.astype(np.float32).copy()
    sk = skin(rgb)
    if not sk.any():
        return g
    cloth = (g > 0.5) & ~sk
    k = np.ones((2 * band + 1, 2 * band + 1), np.uint8)
    border = (cv2.dilate(sk.astype(np.uint8), k) > 0) & (cv2.dilate(cloth.astype(np.uint8), k) > 0)
    if not border.any():
        return g
    f = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 1:].astype(np.float32)  # chroma only: cloth in the hand's
    # shadow is darker, not pinker; RGB took that darkening for skin and left a grey ring
    deep_cloth = (cv2.erode(cloth.astype(np.uint8), k) > 0).astype(np.float32)
    deep_skin = (cv2.erode(sk.astype(np.uint8), k) > 0).astype(np.float32)

    def local_mean(m):
        den = cv2.GaussianBlur(m, (0, 0), 3 * band)
        num = np.stack([cv2.GaussianBlur(f[..., c] * m, (0, 0), 3 * band) for c in range(f.shape[-1])], -1)
        return num / np.maximum(den, 1e-4)[..., None], den
    c_mean, c_w = local_mean(deep_cloth)
    s_mean, s_w = local_mean(deep_skin)
    d = c_mean - s_mean
    n2 = (d * d).sum(-1)
    a = ((f - s_mean) * d).sum(-1) / np.maximum(n2, 1e-3)
    ok = border & (n2 > 8 ** 2) & (c_w > 1e-3) & (s_w > 1e-3)
    g[ok] = np.clip(a[ok], 0, 1)
    return g


def skin_not_cloth(rgb: np.ndarray, sk: np.ndarray, cloth: np.ndarray, sigma: float | None = None) -> np.ndarray:
    """The `sk` px (a global skin colour rule) that really are skin here: a px is dropped from skin when its colour
    (LAB) is nearer the cloth nearby than the skin nearby (local means of the clear cloth = `cloth` minus skin, and
    the clear skin = skin outside `cloth`, within ~`sigma` px). Shaded white cloth next to an arm takes the arm's
    warm cast and passed the global rule; against the arm's own colour it is still far lighter. Where one side has
    no clear px nearby the rule's answer stays."""
    h, w = sk.shape
    sigma = sigma or max(max(h, w) * 0.01, 4.0)
    if not sk.any():
        return sk
    f = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    k = np.ones((5, 5), np.uint8)
    deep_c = (cv2.erode((cloth & ~sk).astype(np.uint8), k) > 0).astype(np.float32)

    def local_mean(m):
        den = cv2.GaussianBlur(m, (0, 0), sigma)
        num = np.stack([cv2.GaussianBlur(f[..., c] * m, (0, 0), sigma) for c in range(3)], -1)
        return num / np.maximum(den, 1e-4)[..., None], den
    c_mean, c_w = local_mean(deep_c)
    # the skin model only from skin well away from the cloth: the shaded strip in question lies along the cloth and
    # would otherwise be its own reference
    far = cv2.distanceTransform((~cloth).astype(np.uint8), cv2.DIST_L2, 3) > sigma
    deep_s = (cv2.erode((sk & far).astype(np.uint8), k) > 0).astype(np.float32)
    s_mean, s_w = local_mean(deep_s)
    ok = sk & (c_w > 1e-2) & (s_w > 1e-2)
    near_cloth = np.linalg.norm(f - c_mean, axis=-1) < np.linalg.norm(f - s_mean, axis=-1)
    return sk & ~(ok & near_cloth)


DEFAULT_OPTS = {"guide": "white", "gaps": True, "skin_unmix": True, "edge": "guided", "edge_band": 6, "smooth": 0.0,
                "unmix_band": 2, "grow": 0, "snap": None}


def snap_labels(lab: np.ndarray, photo: np.ndarray, radii=(12, 6, 3), eps: float = 1e-3) -> np.ndarray:
    """Every border of the label map (garment / wall, garment / hand, panel / panel) moved onto the photo's own
    edge nearby: each label's indicator is guided-filtered by the photo (LAB) and the strongest wins, in a band
    of +-r px round the borders, coarse to fine. A hand's outline stops being GrabCut's px-by-px staircase."""
    g = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32) / 255
    out = lab.copy()
    for r in radii:
        vals = [int(v) for v in np.unique(out)]
        if len(vals) < 2:
            break
        k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
        band = np.zeros(out.shape, bool)
        score = np.full(out.shape, -1e9, np.float32)
        best = out.copy()
        # each channel weighted by its local variance: a flat channel (a white garment on a grey wall has no colour
        # edge, only a light one) would otherwise vote with the plain box mean and drown the one real edge
        box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))  # noqa: E731
        wts = [box(g[..., c] * g[..., c]) - box(g[..., c]) ** 2 + 1e-5 for c in range(3)]
        wsum = sum(wts)
        for v in vals:
            m = (out == v).astype(np.uint8)
            band |= (cv2.dilate(m, k) > 0) & ~(cv2.erode(m, k) > 0)
            acc = sum(wts[c] * guided_filter(g[..., c], m.astype(np.float32), r, eps) for c in range(3)) / wsum
            better = acc > score
            score[better], best[better] = acc[better], v
        out = np.where(band, best, out)
    return out


def grabcut_band(garment: np.ndarray, photo: np.ndarray, band: int = 6, iterations: int = 3) -> np.ndarray:
    """The silhouette re-decided in a band of +-`band` px by GrabCut on `photo` (inside the band: probable, the
    current side; deeper: sure). Colour models are learned from the whole garment and its surroundings, so a
    crease or a hand's edge goes to the side whose colours it has. Hard 0/1 result (float)."""
    g = garment > 0.5
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    inner = cv2.erode(g.astype(np.uint8), k) > 0
    outer = cv2.dilate(g.astype(np.uint8), k) > 0
    mask = np.full(g.shape, cv2.GC_BGD, np.uint8)
    mask[outer] = cv2.GC_PR_BGD
    mask[g] = cv2.GC_PR_FGD
    mask[inner] = cv2.GC_FGD
    ys, xs = np.nonzero(outer)
    pad = 4 * band
    y0, y1 = max(0, ys.min() - pad), min(g.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(g.shape[1], xs.max() + pad + 1)
    sub = np.ascontiguousarray(mask[y0:y1, x0:x1])
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.setRNGSeed(0)  # GrabCut's k-means is random: the same photo, the same map
        cv2.grabCut(np.ascontiguousarray(cv2.cvtColor(photo[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)), sub, None, bgd, fgd,
                    iterations, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return garment
    out = np.zeros(g.shape, np.float32)
    out[y0:y1, x0:x1] = ((sub == cv2.GC_FGD) | (sub == cv2.GC_PR_FGD)).astype(np.float32)
    return out


def unmix_edge(garment: np.ndarray, photo: np.ndarray, band: int = 2, min_contrast: float = 20.0) -> np.ndarray:
    """A soft silhouette: the px within `band` of the hard edge get the share of garment in their colour (LAB,
    projected between the local garment colour and the local colour outside), where the two differ by at least
    `min_contrast`. The rest stays as it was."""
    g = garment > 0.5
    f = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    k = np.ones((2 * band + 1, 2 * band + 1), np.uint8)
    edge = (cv2.dilate(g.astype(np.uint8), k) > 0) & ~(cv2.erode(g.astype(np.uint8), k) > 0)
    deep_in = (cv2.erode(g.astype(np.uint8), k) > 0).astype(np.float32)
    deep_out = (~(cv2.dilate(g.astype(np.uint8), k) > 0)).astype(np.float32)

    def local_mean(m):
        den = cv2.GaussianBlur(m, (0, 0), 4)
        num = np.stack([cv2.GaussianBlur(f[..., c] * m, (0, 0), 4) for c in range(3)], -1)
        return num / np.maximum(den, 1e-4)[..., None], den
    gi, wi = local_mean(deep_in)
    go, wo = local_mean(deep_out)
    d = gi - go
    n2 = (d * d).sum(-1)
    a = ((f - go) * d).sum(-1) / np.maximum(n2, 1e-3)
    ok = edge & (n2 > min_contrast ** 2) & (wi > 1e-3) & (wo > 1e-3)
    out = garment.astype(np.float32).copy()
    out[ok] = np.clip(a[ok], 0, 1)
    return out


def build(rgb: np.ndarray, painted: np.ndarray, refine: bool = False,
          original: np.ndarray | None = None, opts: dict | None = None,
          white: np.ndarray | None = None) -> dict:  # noqa: C901
    """Everything from the photo and the painted map: {labels (h, w) int, garment (h, w) float, pieces: [{piece,
    code, printable, z, area}], matrix}. `opts` (DEFAULT_OPTS): guide = the photo the edges snap to (white: the
    white garment, original: the photo as uploaded, both: their average guide), gaps = close the crease gaps,
    skin_unmix = soft border on hands, edge = guided (the guided filter alone) | grabcut (then GrabCut in a band
    on the original) | unmix (then colour unmixing of the silhouette on the original) | grabcut+unmix."""
    o = {**DEFAULT_OPTS, **(opts or {})}
    h, w = rgb.shape[:2]
    orig = rgb if original is None else (original if original.shape[:2] == (h, w) else
                                         cv2.resize(original, (w, h), interpolation=cv2.INTER_AREA))
    guide = {"white": rgb, "original": orig,
             "both": ((rgb.astype(np.uint16) + orig) // 2).astype(np.uint8)}[o["guide"]]
    lab = classify(cv2.resize(painted, (w, h), interpolation=cv2.INTER_NEAREST))
    lab = clean(lab)
    if o["gaps"]:
        lab = close_gaps(lab, rgb, original)
    first = garment_from_map(guide, lab)
    lab, m = align(lab, first)
    garment = garment_from_map(guide, lab)
    if white is not None:  # the map was painted on the original; the white photo's own outline for its light
        wv = white if white.shape[:2] == (h, w) else cv2.resize(white, (w, h), interpolation=cv2.INTER_AREA)
        garment_white = garment_from_map(wv, lab)
    else:
        garment_white = garment_from_map(rgb, lab) if o["guide"] != "white" else garment  # the white photo's own
    if "grabcut" in o["edge"]:
        before = garment > 0.5
        garment = grabcut_band(garment, orig, int(o["edge_band"]))
        if o.get("skin_cut", True):  # GrabCut takes dark nails / shaded fingers for cloth: skin it added goes again
            sk = skin(orig) & skin(rgb)  # both agree: the white photo keeps hands, its cloth is white
            sk = cv2.morphologyEx(sk.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            if o.get("skin_local", True):  # shaded cloth beside an arm passes the global rule: ask the colours nearby
                sk = skin_not_cloth(orig, sk, before)
            if o.get("skin_trust_map"):  # warm shaded cloth beside an arm is skin-coloured (L/a/b as the arm): where
                # the painted map, shrunk by n px (its 2-4 px shift), still says garment, GrabCut's px stays cloth
                n = int(o["skin_trust_map"])
                inner = cv2.erode((lab > 0).astype(np.uint8), np.ones((2 * n + 1, 2 * n + 1), np.uint8)) > 0
                sk = sk & ~inner
            garment[sk & ~before] = 0
            # and what is enclosed by that skin (a nail inside a finger) when it was not cloth before either
            n, cc, st, _ = cv2.connectedComponentsWithStats(((garment > 0.5) & ~before).astype(np.uint8), connectivity=4)
            for i in range(1, n):
                part = cc == i
                ring = cv2.dilate(part.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~part
                if ring.any() and (sk[ring].mean() > 0.6):
                    garment[part] = 0
    if o.get("union_white") and o["guide"] != "white":  # cloth in deep shade looks like the wall to GrabCut;
        # the white photo's own outline still has it (skin never: a hand stays out)
        sk = skin(orig) & skin(rgb)
        garment = np.maximum(garment, np.where(sk, 0, (garment_white > 0.5).astype(np.float32)))
    if o["smooth"]:  # GrabCut decides px by px: staircases and 1 px spurs; the outline smoothed, still hard
        garment = (cv2.GaussianBlur((garment > 0.5).astype(np.float32), (0, 0), float(o["smooth"])) > 0.5).astype(np.float32)
    if o["grow"]:  # over the photo's own blended edge px (the 2D masks do the same): no rim of old cloth
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(o["grow"]) + 1,) * 2)
        garment = cv2.dilate((garment > 0.5).astype(np.uint8), k).astype(np.float32)
    if "unmix" in o["edge"]:
        garment = unmix_edge(garment, orig, int(o["unmix_band"]))
    if o["skin_unmix"]:
        garment = soft_skin_edge(garment, guide if o["guide"] != "white" else rgb)
    # thin things in front (a necklace) are not found yet: thin_in_front() mistook knit texture for them in tests
    g = garment > 0.5
    lab = np.where(g, lab, 0)
    lab = np.where(g & (lab <= 0), _fill_unknown(lab, where=lab <= 0), lab)  # from the panels, not the wall
    lab = np.where(g, lab, 0)
    if refine:
        lab = refine_seams(lab, garment, rgb)
    for v in range(1, len(NAMES) + 1):
        if (lab == v).sum() < 0.0015 * h * w:
            lab[lab == v] = 0
    pieces = pieces_of(lab)
    lab = np.where(g & (lab <= 0), _fill_unknown(lab, where=lab <= 0), lab)
    # the soft rim (a hand's blended edge, the unmixed silhouette) belongs to its panel too: a px the garment
    # partly covers but no panel does is painted the base colour, a blue-grey ring round the hand
    rim = (garment > 0.02) & (lab <= 0)
    if rim.any():
        lab = np.where(rim, _fill_unknown(lab, where=lab <= 0), lab)
    if o["snap"]:  # every border onto the photo's edges; the garment is what the snapped map covers
        lab = snap_labels(np.where(garment > 0.5, lab, 0), guide, tuple(o["snap"]))
        garment = (lab > 0).astype(np.float32)
        if o["grow"]:  # again over the blended edge px the snap put just outside
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(o["grow"]) + 1,) * 2)
            garment = cv2.dilate(garment.astype(np.uint8), k).astype(np.float32)
        # no soft_skin_edge here: its px-by-px alpha relabelled the rim and the hand's outline was a staircase again
        rim = (garment > 0.02) & (lab <= 0)
        if rim.any():
            lab = np.where(rim, _fill_unknown(lab, where=lab <= 0), lab)
        pieces = pieces_of(lab)
    if o.get("hem_fit", True):  # the body / hem-rib seam: onto the photo's groove, smooth (no staircase)
        lab = fit_hem(lab, orig)
    if o.get("seam_fit"):  # every other panel / panel seam: smoothed, onto a strong groove where there is one
        sf = o["seam_fit"] if isinstance(o["seam_fit"], dict) else {}
        lab = fit_seams(lab, orig, **sf)
    return {"labels": lab, "garment": garment, "garment_white": garment_white, "pieces": pieces,
            "matrix": m.tolist()}


def fit_hem(lab: np.ndarray, photo: np.ndarray, up: int = 4, down: int = 10, smooth: float = 6.0,
            min_depth: float = 6.0) -> np.ndarray:
    """The border between a body panel and the hem rib, column by column, moved onto the darkest groove of the
    photo from `up` px above to `down` px below it (the seam: the body's rolled edge sits on it, the rib starts
    under it), then smoothed along x (median 31, gaussian `smooth`). The image model's map put it 5-7 px too high
    with 1 px steps: a wavy band of unprinted rib over the body (red sweatshirt, 2026-12-01). Garment / not-garment
    is not changed, only which panel a px belongs to."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    hem = NAMES.index("hem") + 1
    if not (lab == hem).any():
        return lab
    h, w = lab.shape
    L = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    Ls = cv2.GaussianBlur(L, (0, 0), sigmaX=3, sigmaY=0.7)
    upper = (lab[:-1] > 0) & (lab[:-1] != hem) & (lab[1:] == hem)
    cols = np.nonzero(upper.any(0))[0]
    if len(cols) < 20:
        return lab
    yb = upper[:, cols].argmax(0).astype(float)  # the first body -> hem step from the top, per column
    above = lab[yb.astype(int), cols]
    cand = np.empty(len(cols))
    deep = np.zeros(len(cols), bool)
    for i, (x, y) in enumerate(zip(cols, yb.astype(int))):
        y0, y1 = max(0, y - up), min(h - 1, y + down)
        seg = Ls[y0:y1 + 1, x]
        k = int(np.argmin(seg))
        deep[i] = float(np.median(seg) - seg[k]) >= min_depth
        cand[i] = y0 + k if deep[i] else y  # no visible groove here: the map's line stays
    if deep.mean() < 0.5:  # a black hoodie: the rib's own ribs are as dark as the seam (depth ~2 vs 14-19)
        return lab
    cand = gaussian_filter1d(median_filter(cand, size=31, mode="nearest"), smooth, mode="nearest")
    out = lab.copy()
    for x, yo, yn, a in zip(cols, yb.astype(int), np.round(cand).astype(int), above):
        top = yo + 1
        if yn + 1 > top:
            seg = out[top:yn + 1, x]
            seg[seg == hem] = a
        elif yn + 1 < top:
            seg = out[yn + 1:top, x]
            seg[(seg > 0) & (seg != hem)] = hem
    return out


def _blur_norm(v: np.ndarray, wgt: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Normalised convolution: `v` averaged with weights `wgt` (gaussian `sigma`); (mean, weight sum)."""
    num = cv2.GaussianBlur((v * wgt).astype(np.float32), (0, 0), sigma)
    den = cv2.GaussianBlur(wgt.astype(np.float32), (0, 0), sigma)
    return num / np.maximum(den, 1e-6), den


def fit_seams(lab: np.ndarray, photo: np.ndarray, reach: int = 6, smooth: float = 6.0, min_depth: float = 1e9,
              along: float = 12.0, min_len: int = 40) -> np.ndarray:
    """Every border between two panels (not the hem: fit_hem) as a smooth curve, like fit_hem does for the hem:
    the signed distance to the border is averaged (gaussian `smooth`) inside a band of `reach` px, so its zero line
    loses the image model's 1-3 px wobble and steps. Where the photo has a groove at least `min_depth` (L) deeper
    than its surroundings within `reach` px across the border, the border is moved onto it; the moves are averaged
    along the border (gaussian `along`), so a seam is never bent px by px. Garment / not-garment is not changed."""
    hem = NAMES.index("hem") + 1
    L = cv2.GaussianBlur(cv2.cvtColor(photo, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32), (0, 0), 1.2)
    h, w = lab.shape
    k3 =np.ones((3, 3), np.uint8)
    out = lab.copy()
    vals = [v for v in np.unique(lab) if v > 0 and v != hem]
    for i, a in enumerate(vals):
        for b in vals[i + 1:]:
            ma, mb = out == a, out == b
            edge = ma & (cv2.dilate(mb.astype(np.uint8), k3) > 0)
            if edge.sum() < min_len:
                continue
            da = cv2.distanceTransform((~ma).astype(np.uint8), cv2.DIST_L2, 5)
            db = cv2.distanceTransform((~mb).astype(np.uint8), cv2.DIST_L2, 5)
            pair = ma | mb
            band = pair & (np.minimum(da, db) <= reach)
            s = np.clip(db - da, -2 * reach, 2 * reach)  # > 0 in a, < 0 in b
            s_sm, _ = _blur_norm(s, pair.astype(np.float32), smooth)
            off = np.zeros((h, w), np.float32)
            if min_depth < 1e8:
                gy, gx = np.gradient(s_sm)
                nrm = np.hypot(gx, gy) + 1e-6
                nx, ny = gx / nrm, gy / nrm  # towards a
                ey, ex = np.nonzero(edge)
                ts = np.arange(-reach, reach + 1, dtype=np.float32)
                px = ex[None, :] + ts[:, None] * nx[ey, ex][None, :]
                py = ey[None, :] + ts[:, None] * ny[ey, ex][None, :]
                prof = cv2.remap(L, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
                k = prof.argmin(0)
                depth = np.median(prof, 0) - prof[k, np.arange(len(k))]
                o = np.where(depth >= min_depth, ts[k], 0.0).astype(np.float32)
                sparse_o = np.zeros((h, w), np.float32)
                sparse_w = np.zeros((h, w), np.float32)
                sparse_o[ey, ex] = o
                sparse_w[ey, ex] = 1.0
                off, den = _blur_norm(sparse_o, sparse_w, along)
                off[den < 1e-3] = 0
            new = s_sm - off
            out[band & (new > 0)] = a
            out[band & (new <= 0)] = b
    return out


def pieces_of(lab: np.ndarray, min_frac: float = 0.0) -> list[dict]:
    """[{piece, code, printable, z, area, label}] of the panels present in a label map."""
    h, w = lab.shape
    out = []
    for v in range(1, len(NAMES) + 1):
        area = int((lab == v).sum())
        if area == 0 or area < min_frac * h * w:
            continue
        name = NAMES[v - 1]
        code, printable, z, _ = PALETTE[name]
        out.append({"piece": name, "code": code, "printable": printable, "z": z, "area": area, "label": v})
    return out


def vote_maps(maps: list[np.ndarray], max_gap: float | None = None) -> np.ndarray:
    """Several classified paint maps of one photo (classify(), same size) as one: each later map's labels are
    renamed to the first map's label they overlap most (a mirrored paint swaps the sleeves), then every px takes
    the label whose signed distance, averaged over the maps, is lowest - each border lands midway between the
    maps' borders, so an image model's shift that differs between the paints cancels."""
    ref = maps[0]
    fixed = [ref]
    for m in maps[1:]:
        out = m.copy()
        for v in np.unique(m):
            if v <= 0:
                continue
            under = ref[m == v]
            under = under[under > 0]
            if under.size:
                out[m == v] = np.bincount(under).argmax()
        fixed.append(out)
    vals = sorted(set().union(*(set(np.unique(m).tolist()) for m in fixed)) - {-1})
    best = np.full(ref.shape, np.inf, np.float32)
    lab = np.zeros(ref.shape, np.int32)
    for v in vals:
        sd = np.zeros(ref.shape, np.float32)
        for m in fixed:
            inside = (m == v).astype(np.uint8)
            if not inside.any():
                sd += 1e4
                continue
            sd += cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5) - cv2.distanceTransform(inside, cv2.DIST_L2, 5)
        better = sd < best
        best[better] = sd[better]
        lab[better] = v
    if max_gap:  # where the paints disagree over a strip wider than max_gap, one of them is wrong, not shifted:
        # the mean of two different shapes is neither - the first map stays there
        diff = np.zeros(ref.shape, bool)
        for m in fixed[1:]:
            diff |= m != ref
        half = cv2.distanceTransform(diff.astype(np.uint8), cv2.DIST_L2, 5)
        n, cc = cv2.connectedComponents(diff.astype(np.uint8), connectivity=8)
        if n > 1:
            wide = np.bincount(cc[diff], weights=(half[diff] > max_gap / 2).astype(float), minlength=n) > 0
            keep = wide[cc] & diff
            lab[keep] = ref[keep]
    return lab


def crop_boxes(h: int, w: int, frac: float = 0.6) -> list[tuple[int, int, int, int]]:
    """Four overlapping crops (x0, y0, x1, y1), each `frac` of the photo with its aspect: painted one by one at the
    photo's full size, each border is drawn 1/frac times finer."""
    cw, ch = int(round(w * frac)), int(round(h * frac))
    return [(x0, y0, x0 + cw, y0 + ch) for y0 in (0, h - ch) for x0 in (0, w - cw)]


def merge_crops(full: np.ndarray, crops: list[tuple[tuple[int, int, int, int], np.ndarray]],
                feather: float = 0.2, cap: float = 40.0) -> np.ndarray:
    """The classified map of the whole photo, refined by maps painted on crops of it (crops: [(box, labels at any
    size)]): each crop's labels are renamed to the whole map's label they overlap most (the image model, seeing part
    of a person, may swap the sleeves), every label's signed distance is taken at the crop's own resolution and
    shrunk to the box (sub-px borders), then averaged over the crops with weights that fade out over `feather` of
    the box towards an inner crop edge (no seam where crops meet); px take the label of lowest mean distance.
    The whole map only decides where no crop reaches."""
    h, w = full.shape
    vals = sorted(v for v in np.unique(full).tolist() if v >= 0)
    num = {v: np.zeros((h, w), np.float32) for v in vals}
    den = np.zeros((h, w), np.float32)

    def sd(m, v):
        inside = (m == v).astype(np.uint8)
        if not inside.any():
            return np.full(m.shape, cap, np.float32)
        d = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5) - cv2.distanceTransform(inside, cv2.DIST_L2, 5)
        return np.clip(d, -cap, cap)

    for (x0, y0, x1, y1), hi in crops:
        bw, bh = x1 - x0, y1 - y0
        small = cv2.resize(hi.astype(np.int32), (bw, bh), interpolation=cv2.INTER_NEAREST)
        under = full[y0:y1, x0:x1]
        ren = hi.copy()
        for v in np.unique(hi):
            if v <= 0:
                continue
            u = under[small == v]
            u = u[u > 0]
            ren[hi == v] = np.bincount(u).argmax() if u.size else -1
        ys, xs = np.mgrid[0:bh, 0:bw].astype(np.float32)
        ramp = np.ones((bh, bw), np.float32)
        fx, fy = max(1.0, feather * bw), max(1.0, feather * bh)
        if x0 > 0:
            ramp = np.minimum(ramp, xs / fx)
        if x1 < w:
            ramp = np.minimum(ramp, (bw - 1 - xs) / fx)
        if y0 > 0:
            ramp = np.minimum(ramp, ys / fy)
        if y1 < h:
            ramp = np.minimum(ramp, (bh - 1 - ys) / fy)
        ramp = np.clip(ramp, 0, 1) + 1e-4
        scale = bw / hi.shape[1]
        for v in vals:
            s = cv2.resize(sd(ren, v), (bw, bh), interpolation=cv2.INTER_AREA) * scale
            num[v][y0:y1, x0:x1] += ramp * s
        den[y0:y1, x0:x1] += ramp
    eps = 1e-6
    best = np.full((h, w), np.inf, np.float32)
    lab = np.zeros((h, w), np.int32)
    for v in vals:
        mean = (num[v] + eps * sd(full, v)) / (den + eps)
        better = mean < best
        best[better] = mean[better]
        lab[better] = v
    return lab


def to_colours(lab: np.ndarray) -> np.ndarray:
    """The label map as the palette's colours (black = not garment): what the pixel editor paints."""
    pal = np.zeros((len(NAMES) + 1, 3), np.uint8)
    for i, n in enumerate(NAMES):
        pal[i + 1] = PALETTE[n][3]
    return pal[np.clip(lab, 0, len(NAMES))]


def from_colours(rgb: np.ndarray) -> np.ndarray:
    """A painted colour map back to labels, exact colours only (anything else: not garment)."""
    lab = np.zeros(rgb.shape[:2], np.int32)
    for i, n in enumerate(NAMES):
        lab[(rgb == np.array(PALETTE[n][3], np.uint8)).all(-1)] = i + 1
    return lab


def split_cuffs(lab: np.ndarray, pieces: list[dict]) -> list[dict]:
    """The one cuff colour as cuffL / cuffR: the sleeve it is sewn to (the L / R sleeve it touches more), else the
    side of the photo it lies on (arms folded across the body put a cuff on the other sleeve's side)."""
    out = [p for p in pieces if p["piece"] != "cuff"]
    cuff = next((p for p in pieces if p["piece"] == "cuff"), None)
    if cuff is None:
        return out
    sleeve = {p["piece"]: p["label"] for p in pieces if p["piece"] in ("L", "R")}
    n, cc, stats, cent = cv2.connectedComponentsWithStats((lab == cuff["label"]).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 50:
            continue
        ring = cv2.dilate((cc == i).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        touch = {s: int((ring & (lab == v)).sum()) for s, v in sleeve.items()}
        if touch.get("L", 0) != touch.get("R", 0) and max(touch.values(), default=0) >= 10:
            side = "cuffL" if touch.get("L", 0) > touch.get("R", 0) else "cuffR"
        else:
            side = "cuffL" if cent[i][0] > lab.shape[1] / 2 else "cuffR"
        if any(p["piece"] == side for p in out):
            side += str(i)
        out.append({**cuff, "piece": side, "mask": (cc == i)})
    return out


def _soft_panels(lab: np.ndarray, sigma: float = 0.8) -> dict[int, np.ndarray]:
    """Each panel's share of every pixel, anti-aliased (blurred one-hot maps normalised inside the garment): the
    hard 1 px steps of the label map would show as a jagged edge on the pictures drawn from it."""
    soft = {}
    for v in range(1, len(NAMES) + 1):
        m = lab == v
        if m.any():
            soft[v] = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma)
    return soft


def _smooth_contours(m: np.ndarray, k: int = 5) -> list[np.ndarray]:
    """The mask's outlines, each point averaged with its k neighbours along the line (no pixel staircase)."""
    out = []
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in contours:
        pts = c[:, 0, :].astype(np.float32)
        if len(pts) > 2 * k:
            ker = np.ones(2 * k + 1, np.float32) / (2 * k + 1)
            pts = np.stack([np.convolve(np.concatenate([pts[-k:, i], pts[:, i], pts[:k, i]]), ker, "valid")
                            for i in range(2)], -1)
        out.append(np.rint(pts * 16).astype(np.int32)[:, None, :])
    return out


def overlay(rgb: np.ndarray, lab: np.ndarray, garment: np.ndarray) -> np.ndarray:
    """The photo with each panel tinted its colour and its outline drawn (to check the split by eye), edges soft
    as the mockup's, and an out-of-focus edge's outer half shown as the backdrop (as the mockup does)."""
    from fullprint.render import _backdrop_behind, _cloth_fringe, _matte
    hard = (lab > 0).astype(np.float32)
    matte = _matte(rgb, hard)
    base = rgb.astype(np.float32) / 255
    fringe = np.maximum(np.maximum(matte, _matte(rgb, hard, wide=True)), _cloth_fringe(rgb, (lab > 0).astype(np.uint8)))
    base = np.where(hard[..., None] > 0, base, _backdrop_behind(base, fringe))
    rgbf = base * 255
    out = rgbf * 0.55
    soft = _soft_panels(lab)
    if soft:
        total = sum(soft.values())
        for v in soft:
            soft[v] = soft[v] / np.maximum(total, 1e-6) * matte
    for v, w in soft.items():
        col = np.array(PALETTE[NAMES[v - 1]][3], np.float32)
        out += w[..., None] * col * 0.45
    img = np.clip(out, 0, 255).astype(np.uint8)
    for v in range(1, len(NAMES) + 1):
        m = (lab == v).astype(np.uint8)
        if not m.any():
            continue
        cv2.polylines(img, _smooth_contours(m), True, (255, 255, 255), 1, cv2.LINE_AA, shift=4)
    return img


def cutouts(rgb: np.ndarray, lab: np.ndarray, garment: np.ndarray) -> dict[str, np.ndarray]:
    """One RGBA layer per panel, matted like a cut-out made by hand: alpha soft as the photo's edge (the whole
    blurred band where the photo is out of focus), and the colour there the cloth's own, the backdrop mixed into
    those px taken out (else the cut-out keeps a rim of wall colour). Panels share the seams: laid over each other
    they add up to the garment."""
    from fullprint.render import _backdrop_behind, _matte
    out = {}
    soft = _soft_panels(lab)
    if not soft:
        return out
    hard = (lab > 0).astype(np.float32)
    alpha = np.maximum(_matte(rgb, hard), _matte(rgb, hard, wide=True))
    alpha = np.where(alpha < 0.06, 0, alpha)  # the filters' faint tails past a sharp edge
    # colour: un-mix I = a F + (1 - a) B with B the backdrop round the edge; very faint px take the cloth's colour
    # from just inside (normalized convolution)
    p = rgb.astype(np.float32) / 255
    edge = (alpha > 0.01) & (alpha < 0.98)
    if edge.any():
        b = _backdrop_behind(p, alpha)
        f = np.clip((p - (1 - alpha[..., None]) * b) / np.maximum(alpha[..., None], 1e-3), 0, 1)
        core = (alpha >= 0.98).astype(np.float32)
        fill = p.copy()
        done = core > 0
        for sigma in (2.0, 5.0, 12.0):
            num = cv2.GaussianBlur(p * core[..., None], (0, 0), sigma)
            den = cv2.GaussianBlur(core, (0, 0), sigma)
            use = ~done & (den > 1e-3)
            fill[use] = num[use] / den[use, None]
            done |= use
        t = np.clip((alpha - 0.6) / 0.35, 0, 1)[..., None]  # trust the un-mixed colour only near the cloth
        p = np.where(edge[..., None], t * f + (1 - t) * fill, p)
    colour = (np.clip(p, 0, 1) * 255 + 0.5).astype(np.uint8)
    total = sum(soft.values())
    _, near = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 3,
                                              labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(lab > 0)
    lut = np.zeros(int(near.max()) + 1, np.int32)
    lut[near[ys, xs]] = lab[ys, xs]
    nearest = np.where(lab > 0, lab, lut[near])
    for v, w in soft.items():
        share = np.where(lab > 0, w / np.maximum(total, 1e-6), (nearest == v).astype(np.float32))
        a = alpha * share
        out[NAMES[v - 1]] = np.dstack([colour, (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)])
    return out
