"""Step 3: AI turns the garment into plain white fabric; we verify it did not move anything."""
import cv2
import numpy as np
from PIL import Image


NORMALIZE_KEEP = (
    "Keep EVERYTHING else identical: same framing, same camera angle, same pose, same garment shape, size "
    "and position, same background. Do not crop, zoom, move or redraw anything else. If the product is cut "
    "off by an edge of the photo, keep it cut off exactly there: do not complete or redraw the hidden part."
)
# Generic prompt; the analyze step's plan words a photo-specific one.
NORMALIZE_PROMPT = (
    "Edit this photo: remove every printed design, graphic, text and logo from the garment and change the "
    "garment fabric color to plain white, keeping its folds, wrinkles, shading and fabric texture. "
    + NORMALIZE_KEEP
)


CAP_NORMALIZE_PROMPT = (
    "Edit this photo: remove every printed design, graphic, text and logo from the cap's printed front panel and "
    "brim, and change those printed panels to plain white fabric, keeping their folds, curvature, shading and "
    "texture. The mesh side and back panels keep their own colour. "
    + NORMALIZE_KEEP
)
PROMPTS = {"cap": CAP_NORMALIZE_PROMPT}  # print kind -> its own prompt (else NORMALIZE_PROMPT)


class NormalizeError(RuntimeError):
    pass


def _edges(img: Image.Image, scale: float) -> np.ndarray:
    gray = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(small, cv2.CV_32F, 1, 0), cv2.Sobel(small, cv2.CV_32F, 0, 1))
    mag = cv2.GaussianBlur(mag, (0, 0), 2)
    return mag / (mag.max() + 1e-6)


def align(reference: Image.Image, moving: Image.Image, max_shift_px: float = 40, min_cc: float = 0.5,
          scale: float = 0.25):
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        cc, warp = cv2.findTransformECC(_edges(reference, scale), _edges(moving, scale), warp,
                                        cv2.MOTION_AFFINE, criteria, None, 5)
    except cv2.error as exc:
        return False, None, {"cc": 0.0, "error": str(exc).splitlines()[-1]}
    warp[:, 2] /= scale
    shift = float(np.hypot(warp[0, 2], warp[1, 2]))
    scale_dev = float(abs(np.linalg.det(warp[:, :2]) - 1))
    info = {"cc": round(float(cc), 4), "shift_px": round(shift, 2), "scale_dev": round(scale_dev, 4)}
    return cc >= min_cc and shift <= max_shift_px and scale_dev <= 0.05, warp, info


def _silhouette(img: Image.Image, min_dist: float = 25) -> np.ndarray:
    """1 where the photo differs from its border color (Lab distance): the product's outline on a plain backdrop."""
    lab = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    rim = np.concatenate([lab[:8].reshape(-1, 3), lab[-8:].reshape(-1, 3),
                          lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)])
    mask = (np.linalg.norm(lab - np.median(rim, axis=0), axis=2) > min_dist).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def align_silhouette(reference: Image.Image, moving: Image.Image, max_shift_px: float = 40,
                     min_iou: float = 0.88, max_area: float = 0.7):
    """Fallback of `align` when the print covers the whole product (poster, canvas): removing it changes
    most edges, so the edge match fails although nothing moved (job 20261014-003258-1d7e: cc 0.25-0.31 on
    outputs that lined up). Matches the product's outline on a plain backdrop instead, translation only:
    it catches a moved or re-composed product, not a scale change of a few %. A busy backdrop (outline >
    max_area of the photo) is not checked."""
    a, b = _silhouette(reference), _silhouette(moving)
    if not 0.03 <= a.mean() <= max_area:
        return False, None, {"silhouette": "backdrop is not plain"}
    (dx, dy), _ = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32))
    warp = np.float32([[1, 0, dx], [0, 1, dy]])
    moved = cv2.warpAffine(b, warp, (a.shape[1], a.shape[0]), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    iou = float((a & moved).sum() / max(1, (a | moved).sum()))
    shift = float(np.hypot(dx, dy))
    info = {"silhouette_iou": round(iou, 4), "shift_px": round(shift, 2)}
    return iou >= min_iou and shift <= max_shift_px, warp, info


def _changed_blob(reference: Image.Image, moving: Image.Image, scale: float, min_dist: float = 25) -> np.ndarray:
    """1 on the largest solid region whose color changed (the product the AI turned white). Thin lines
    from a misalignment are opened away, so they stay in the backdrop check."""
    a, b = (cv2.GaussianBlur(cv2.resize(cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2LAB)
                                        .astype(np.float32), None, fx=scale, fy=scale,
                                        interpolation=cv2.INTER_AREA), (0, 0), 2)
            for img in (reference, moving))
    mask = cv2.morphologyEx((np.linalg.norm(a - b, axis=2) > min_dist).astype(np.uint8),
                            cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return np.zeros_like(mask)
    blob = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    return cv2.dilate(blob, np.ones((9, 9), np.uint8))


def align_backdrop(reference: Image.Image, moving: Image.Image, max_shift_px: float = 40, min_cc: float = 0.8,
                   max_area: float = 0.7, scale: float = 0.25):
    """Fallback of `align` for a large print on a busy backdrop (job 20261014-061802-b4ac: big square print on
    a dark tee over sunlit asphalt, cc 0.39-0.42 on outputs that lined up; the silhouette check skips busy
    backdrops). Runs the same edge ECC with the changed product masked out, so only the backdrop, which the
    AI must keep, is matched: cc 0.99 there, while a 30px shift or 6% zoom is still measured and refused."""
    blob = _changed_blob(reference, moving, scale)
    if blob.mean() > max_area:
        return False, None, {"backdrop": "product covers the photo"}
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        cc, warp = cv2.findTransformECC(_edges(reference, scale), _edges(moving, scale), warp,
                                        cv2.MOTION_AFFINE, criteria, 1 - blob, 5)
    except cv2.error as exc:
        return False, None, {"backdrop_cc": 0.0, "error": str(exc).splitlines()[-1]}
    warp[:, 2] /= scale
    shift = float(np.hypot(warp[0, 2], warp[1, 2]))
    scale_dev = float(abs(np.linalg.det(warp[:, :2]) - 1))
    info = {"backdrop_cc": round(float(cc), 4), "shift_px": round(shift, 2), "scale_dev": round(scale_dev, 4),
            "changed_area": round(float(blob.mean()), 3)}
    return cc >= min_cc and shift <= max_shift_px and scale_dev <= 0.05, warp, info


def _print_mask(img: Image.Image, scale: float, min_dist: float = 25) -> np.ndarray | None:
    """1 on the print: product pixels far (Lab) from the product's median color, dilated. None when the
    product's outline can't be found (busy backdrop or no product)."""
    sil = _silhouette(img)
    if not 0.03 <= sil.mean() <= 0.95:
        return None
    lab = cv2.resize(cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32), None,
                     fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sil = cv2.erode(cv2.resize(sil, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_NEAREST),
                    np.ones((9, 9), np.uint8))
    if not sil.any():
        return None
    far = np.linalg.norm(lab - np.median(lab[sil > 0], axis=0), axis=2) > min_dist
    return cv2.dilate((far & (sil > 0)).astype(np.uint8), np.ones((9, 9), np.uint8))


def align_unprinted(reference: Image.Image, moving: Image.Image, max_shift_px: float = 40, min_cc: float = 0.5,
                    max_area: float = 0.6, scale: float = 0.25):
    """Fallback of `align` for a product that fills the photo on a plain backdrop (job 20261014-185810-6a9c:
    red sweatshirt over 70% of a white photo, whitened outputs that lined up got cc 0.39-0.41; the silhouette
    check skips it and a white product on white loses its outline; the backdrop is too small and plain for
    `align_backdrop`). Runs the same edge ECC with only the print masked out, so the seams, folds and outline
    are matched: cc 0.65 there, while a 30px shift or 6% zoom is still refused."""
    mask = _print_mask(reference, scale)
    if mask is None or mask.mean() > max_area:
        return False, None, {"unprinted": "no product outline or print covers it"}
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        cc, warp = cv2.findTransformECC(_edges(reference, scale), _edges(moving, scale), warp,
                                        cv2.MOTION_AFFINE, criteria, 1 - mask, 5)
    except cv2.error as exc:
        return False, None, {"unprinted_cc": 0.0, "error": str(exc).splitlines()[-1]}
    warp[:, 2] /= scale
    shift = float(np.hypot(warp[0, 2], warp[1, 2]))
    scale_dev = float(abs(np.linalg.det(warp[:, :2]) - 1))
    info = {"unprinted_cc": round(float(cc), 4), "shift_px": round(shift, 2), "scale_dev": round(scale_dev, 4),
            "print_area": round(float(mask.mean()), 3)}
    return cc >= min_cc and shift <= max_shift_px and scale_dev <= 0.05, warp, info


FALLBACKS = (align_silhouette, align_backdrop, align_unprinted)  # step 1's checks after the edge ECC


def normalize(client, canvas: Image.Image, retries: int = 2, prompt: str = NORMALIZE_PROMPT,
              edit_from: Image.Image | None = None):
    """`edit_from`: the photo the AI edits instead of `canvas` (black first: the black-garment photo, already
    aligned to `canvas`). The output is still matched to `canvas`, whose outline is clear: a white garment on a
    white backdrop has none to match against the black photo."""
    photo = canvas
    attempts = []
    native = None
    for attempt in range(retries + 1):
        out = client.edit_image(edit_from or photo, prompt, attempt=attempt)
        native = list(out.size)  # the size the AI drew it at: ai_layer.make_layer takes the matte there
        out = out.resize(photo.size, Image.LANCZOS)
        ok, warp, info = align(photo, out)
        for fallback_check in FALLBACKS:
            if ok:
                break
            ok, warp, fallback = fallback_check(photo, out)
            info = {**info, **{f"fallback_{k}": v for k, v in fallback.items()}}
        attempts.append(info)
        if ok:
            aligned = Image.fromarray(cv2.warpAffine(np.asarray(out), warp, photo.size,
                                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                                     borderMode=cv2.BORDER_REPLICATE))
            return aligned, {"attempts": attempts, "native": native}
    raise NormalizeError(f"AI output never lined up with the input: {attempts}")
