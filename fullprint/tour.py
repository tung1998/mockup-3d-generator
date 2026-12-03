"""Look at the whole garment's borders in a few pictures instead of guessing where to zoom (a person scans the
outline with their eyes; an agent gets one still picture per call).

tour_boxes: square boxes that together cover every px of the garment's outline and / or every seam between two
pieces, ordered round the garment. sheet: those boxes zoomed side by side, numbered, in pages - one call shows
16 spots at ~5x. marks (the person's own circles drawn in the pixel editor) use the same sheet."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from fullprint import pixels

COLS, PER_PAGE = 4, 16


def border_px(lab: np.ndarray, what: str = "all") -> np.ndarray:
    g = lab > 0
    e = np.zeros(lab.shape, bool)
    r = lab[:, 1:] != lab[:, :-1]
    d = lab[1:] != lab[:-1]
    ro, do = g[:, 1:] != g[:, :-1], g[1:] != g[:-1]
    if what in ("all", "outline"):
        e[:, 1:] |= r & ro
        e[1:] |= d & do
    if what in ("all", "seams"):
        e[:, 1:] |= r & ~ro
        e[1:] |= d & ~do
    return e


def tour_boxes(lab: np.ndarray, what: str = "all", tile: int = 64, focus: np.ndarray | None = None) -> list[list[int]]:
    """Boxes `tile` px square covering the border px (greedy, each box clears the px in its inner 80%), ordered by
    angle round the garment's centre (seams after the outline when `what` = all). `focus`: only border px there."""
    h, w = lab.shape
    out = []
    parts = ("outline", "seams") if what == "all" else (what,)
    gy, gx = np.nonzero(lab > 0)
    cy, cx = (gy.mean(), gx.mean()) if len(gy) else (h / 2, w / 2)
    half, inner = tile // 2, int(tile * 0.4)
    for part in parts:
        e = border_px(lab, part)
        if focus is not None:
            e &= focus
        ys, xs = np.nonzero(e)
        left = np.ones(len(ys), bool)
        boxes = []
        while left.any():
            i = int(np.flatnonzero(left)[0])
            x, y = int(xs[i]), int(ys[i])
            # centre the box on the border px near the seed (so a run fills it)
            near = left & (np.abs(xs - x) <= inner) & (np.abs(ys - y) <= inner)
            mx, my = int(np.median(xs[near])), int(np.median(ys[near]))
            x0, y0 = min(max(0, mx - half), max(0, w - tile)), min(max(0, my - half), max(0, h - tile))
            boxes.append([x0, y0, min(w, x0 + tile), min(h, y0 + tile)])
            cover = (np.abs(xs - mx) <= inner) & (np.abs(ys - my) <= inner)
            left &= ~(cover | (xs == x) & (ys == y))
        boxes.sort(key=lambda b: np.arctan2((b[1] + b[3]) / 2 - cy, (b[0] + b[2]) / 2 - cx))
        out += boxes
    return out


def sheet(base: np.ndarray, lab: np.ndarray, boxes: list, scale: float = 5.0, fill: float = 0.0,
          defects: dict | None = None, labels: list[str] | None = None, frames: list | None = None) -> Image.Image:
    """The boxes zoomed (pixels.view: borders on the px edges, rulers in photo px), COLS a row, each titled with its
    number (or `labels`). `frames`: a box per tile drawn in yellow (a person's mark inside a padded view)."""
    tiles = []
    for i, b in enumerate(boxes):
        img, _ = pixels.view(base, lab, b, scale, fill, True, False,
                             [{"box": frames[i], "text": ""}] if frames and frames[i] else None, defects)
        t = Image.new("RGB", (img.width, img.height + 22), (20, 20, 20))
        t.paste(img, (0, 22))
        ImageDraw.Draw(t).text((6, 3), labels[i] if labels else f"#{i + 1}  x{b[0]}-{b[2]} y{b[1]}-{b[3]}",
                               fill=(255, 220, 0), font=pixels._font(14))
        tiles.append(t)
    if not tiles:
        return Image.new("RGB", (400, 60), (20, 20, 20))
    tw, th = max(t.width for t in tiles), max(t.height for t in tiles)
    cols = min(COLS, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * (tw + 6), rows * (th + 6)), (60, 60, 60))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * (tw + 6), (i // cols) * (th + 6)))
    return out
