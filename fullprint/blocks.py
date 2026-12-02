"""Pattern blocks (the real cut shape of a piece for one size) from an SVG or an ASCII DXF: the largest closed
outline is the cut line, short open segments are notches. Units become the template's (cm by default).

Supported: SVG path (M L H V C S Q T A Z, absolute / relative; arcs as their chord, flattened curves), polygon,
polyline, rect, line, with translate / scale / matrix transforms; DXF LWPOLYLINE, POLYLINE + VERTEX, LINE (lines
chained), $INSUNITS. Not supported (listed as open): DXF SPLINE / ARC / blocks + INSERT, SVG arcs as true arcs."""
import math
import re
import xml.etree.ElementTree as ET

import numpy as np

TO_MM = {"mm": 1.0, "cm": 10.0, "in": 25.4, "inch": 25.4, "pt": 25.4 / 72, "px": 25.4 / 96, "m": 1000.0}
DXF_UNITS = {1: "in", 4: "mm", 5: "cm", 6: "m"}
NOTCH_MAX_MM = 15.0


class BlockError(ValueError):
    pass


def parse(text: str, kind: str, unit: str | None, to_unit: str = "cm") -> dict:
    """{cut: [[x, y]], notches: [[[x, y], [x, y]]], unit} in `to_unit`."""
    if kind == "svg":
        polys, opens, file_unit = _svg(text)
    elif kind == "dxf":
        polys, opens, file_unit = _dxf(text)
    else:
        raise BlockError("a block is svg or dxf")
    src_unit = unit or file_unit or "mm"
    if src_unit not in TO_MM or to_unit not in TO_MM:
        raise BlockError(f"unit: one of {sorted(TO_MM)}")
    k = TO_MM[src_unit] / TO_MM[to_unit]
    closed = [p for p in polys if len(p) >= 3]
    if not closed:
        raise BlockError("no closed outline found in the block")
    cut = max(closed, key=lambda p: abs(_area(p)))
    notches = []
    for seg in opens:
        length = float(np.linalg.norm(np.asarray(seg[-1]) - np.asarray(seg[0]))) * TO_MM[src_unit]
        if 0 < length <= NOTCH_MAX_MM:
            notches.append([seg[0], seg[-1]])
    return {"cut": [[round(x * k, 4), round(y * k, 4)] for x, y in cut],
            "notches": [[[round(a * k, 4), round(b * k, 4)] for a, b in n] for n in notches], "unit": to_unit}


def _area(p) -> float:
    p = np.asarray(p)
    return 0.5 * float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


# --- SVG ----------------------------------------------------------------------------------------------------------------------
def _strip(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _length(value: str | None) -> tuple[float | None, str | None]:
    if not value:
        return None, None
    m = re.fullmatch(r"\s*([0-9.eE+-]+)\s*([a-z]*)\s*", value)
    if not m:
        return None, None
    return float(m.group(1)), (m.group(2) or None)


def _transform(text: str | None) -> np.ndarray:
    m = np.eye(3)
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", text or ""):
        v = [float(x) for x in re.split(r"[\s,]+", args.strip()) if x]
        t = np.eye(3)
        if name == "translate":
            t[0, 2], t[1, 2] = v[0], (v[1] if len(v) > 1 else 0)
        elif name == "scale":
            t[0, 0], t[1, 1] = v[0], (v[1] if len(v) > 1 else v[0])
        elif name == "matrix" and len(v) == 6:
            t = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif name == "rotate":
            a = math.radians(v[0])
            r = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            if len(v) == 3:
                tr, back = np.eye(3), np.eye(3)
                tr[:2, 2], back[:2, 2] = (v[1], v[2]), (-v[1], -v[2])
                r = tr @ r @ back
            t = r
        m = m @ t
    return m


def _apply(m: np.ndarray, pts) -> list:
    if not pts:
        return []
    p = np.asarray(pts, np.float64)
    q = p @ m[:2, :2].T + m[:2, 2]
    return [tuple(x) for x in q.tolist()]


def _bezier(p0, ctrl, p3, n=12):
    pts = [p0, *ctrl, p3]
    out = []
    for t in np.linspace(0, 1, n + 1)[1:]:
        if len(pts) == 4:
            a = (1 - t) ** 3
            b, c, d = 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3
            out.append(tuple(a * np.asarray(pts[0]) + b * np.asarray(pts[1]) + c * np.asarray(pts[2])
                             + d * np.asarray(pts[3])))
        else:
            a, b, c = (1 - t) ** 2, 2 * (1 - t) * t, t ** 2
            out.append(tuple(a * np.asarray(pts[0]) + b * np.asarray(pts[1]) + c * np.asarray(pts[2])))
    return out


def _path(d: str) -> tuple[list, list]:
    """(closed subpaths, open subpaths) of an SVG path."""
    tokens = re.findall(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", d)
    closed, opened = [], []
    cur, start, sub = (0.0, 0.0), (0.0, 0.0), []
    last_ctrl, cmd, i = None, None, 0

    def num():
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    def finish(is_closed):
        nonlocal sub
        if len(sub) >= 2:
            (closed if is_closed else opened).append(sub)
        sub = []

    while i < len(tokens):
        if re.fullmatch(r"[A-Za-z]", tokens[i]):
            cmd = tokens[i]
            i += 1
            if cmd in "Zz":
                finish(True)
                cur = start
                continue
        if cmd is None:
            raise BlockError("an SVG path must start with M")
        rel = cmd.islower()
        c = cmd.upper()
        ox, oy = cur if rel else (0.0, 0.0)
        if c == "M":
            finish(False)
            cur = (ox + num(), oy + num())
            start, sub = cur, [cur]
            cmd = "l" if rel else "L"
        elif c == "L":
            cur = (ox + num(), oy + num())
            sub.append(cur)
        elif c == "H":
            cur = ((cur[0] if rel else 0) + num(), cur[1])
            sub.append(cur)
        elif c == "V":
            cur = (cur[0], (cur[1] if rel else 0) + num())
            sub.append(cur)
        elif c in "CS":
            if c == "C":
                c1 = (ox + num(), oy + num())
            else:
                c1 = (2 * cur[0] - last_ctrl[0], 2 * cur[1] - last_ctrl[1]) if last_ctrl else cur
            c2 = (ox + num(), oy + num())
            end = (ox + num(), oy + num())
            sub += _bezier(cur, [c1, c2], end)
            last_ctrl, cur = c2, end
            continue
        elif c in "QT":
            if c == "Q":
                c1 = (ox + num(), oy + num())
            else:
                c1 = (2 * cur[0] - last_ctrl[0], 2 * cur[1] - last_ctrl[1]) if last_ctrl else cur
            end = (ox + num(), oy + num())
            sub += _bezier(cur, [c1], end)
            last_ctrl, cur = c1, end
            continue
        elif c == "A":
            for _ in range(5):
                num()
            cur = (ox + num(), oy + num())
            sub.append(cur)
        last_ctrl = None
    finish(False)
    return closed, opened


def _svg(text: str):
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise BlockError(f"not an SVG: {exc}")
    width, wunit = _length(root.get("width"))
    vb = [float(v) for v in re.split(r"[\s,]+", (root.get("viewBox") or "").strip()) if v]
    base = np.eye(3)
    unit = None
    if wunit in TO_MM and len(vb) == 4 and width:
        base[0, 0] = base[1, 1] = width / vb[2]  # user units -> the width's unit
        base[:2, 2] = (-vb[0] * width / vb[2], -vb[1] * width / vb[2])
        unit = wunit
    closed, opened = [], []

    def walk(el, m):
        m = m @ _transform(el.get("transform"))
        tag = _strip(el.tag)
        if tag == "path" and el.get("d"):
            c, o = _path(el.get("d"))
            closed.extend(_apply(m, p) for p in c)
            opened.extend(_apply(m, p) for p in o)
        elif tag in ("polygon", "polyline"):
            v = [float(x) for x in re.split(r"[\s,]+", (el.get("points") or "").strip()) if x]
            pts = list(zip(v[0::2], v[1::2]))
            (closed if tag == "polygon" else opened).append(_apply(m, pts))
        elif tag == "rect":
            x, y = float(el.get("x", 0)), float(el.get("y", 0))
            w, h = float(el.get("width", 0)), float(el.get("height", 0))
            closed.append(_apply(m, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]))
        elif tag == "line":
            opened.append(_apply(m, [(float(el.get("x1", 0)), float(el.get("y1", 0))),
                                     (float(el.get("x2", 0)), float(el.get("y2", 0)))]))
        for child in el:
            walk(child, m)

    walk(root, base)
    for p in list(opened):  # an open path whose ends meet is closed
        if len(p) >= 4 and np.linalg.norm(np.asarray(p[0]) - np.asarray(p[-1])) < 1e-6:
            opened.remove(p)
            closed.append(p[:-1])
    return closed, opened, unit


# --- DXF ----------------------------------------------------------------------------------------------------------------------
def _pairs(text: str):
    lines = text.replace("\r\n", "\n").split("\n")
    for k in range(0, len(lines) - 1, 2):
        try:
            yield int(lines[k].strip()), lines[k + 1].strip()
        except ValueError:
            continue


def _dxf(text: str):
    pairs = list(_pairs(text))
    if not pairs:
        raise BlockError("not an ASCII DXF")
    unit = None
    for k, (code, value) in enumerate(pairs):
        if code == 9 and value == "$INSUNITS" and k + 1 < len(pairs):
            unit = DXF_UNITS.get(int(float(pairs[k + 1][1])))
    entities, cur = [], None
    in_entities = False
    for code, value in pairs:
        if code == 2 and value in ("ENTITIES", "BLOCKS"):
            in_entities = True
        if not in_entities:
            continue
        if code == 0:
            cur = {"type": value, "codes": []}
            entities.append(cur)
        elif cur is not None:
            cur["codes"].append((code, value))
    closed, lines, opened = [], [], []
    poly = None
    for e in entities:
        codes = e["codes"]
        if e["type"] == "LWPOLYLINE":
            xs = [float(v) for c, v in codes if c == 10]
            ys = [float(v) for c, v in codes if c == 20]
            flag = next((int(v) for c, v in codes if c == 70), 0)
            pts = list(zip(xs, ys))
            (closed if flag & 1 else opened).append(pts)
        elif e["type"] == "POLYLINE":
            poly = {"pts": [], "closed": bool(next((int(v) for c, v in codes if c == 70), 0) & 1)}
        elif e["type"] == "VERTEX" and poly is not None:
            x = next((float(v) for c, v in codes if c == 10), None)
            y = next((float(v) for c, v in codes if c == 20), None)
            if x is not None and y is not None:
                poly["pts"].append((x, y))
        elif e["type"] == "SEQEND" and poly is not None:
            (closed if poly["closed"] else opened).append(poly["pts"])
            poly = None
        elif e["type"] == "LINE":
            d = dict((c, float(v)) for c, v in codes if c in (10, 20, 11, 21))
            if len(d) == 4:
                lines.append(((d[10], d[20]), (d[11], d[21])))
    chains = _chain(lines)
    for ch in chains:
        if len(ch) >= 4 and np.linalg.norm(np.asarray(ch[0]) - np.asarray(ch[-1])) < 1e-6:
            closed.append(ch[:-1])
        else:
            opened.append(ch)
    for p in list(opened):
        if len(p) >= 4 and np.linalg.norm(np.asarray(p[0]) - np.asarray(p[-1])) < 1e-6:
            opened.remove(p)
            closed.append(p[:-1])
    # DXF y points up: flip, so the block reads like the SVG / the photo
    flip = lambda ps: [[(x, -y) for x, y in p] for p in ps]  # noqa: E731
    return flip(closed), flip(opened), unit


def _chain(lines, tol: float = 1e-6) -> list:
    left = list(lines)
    out = []
    while left:
        a, b = left.pop(0)
        ch = [a, b]
        grown = True
        while grown:
            grown = False
            for k, (p, q) in enumerate(left):
                if np.linalg.norm(np.subtract(ch[-1], p)) < tol:
                    ch.append(q)
                elif np.linalg.norm(np.subtract(ch[-1], q)) < tol:
                    ch.append(p)
                elif np.linalg.norm(np.subtract(ch[0], q)) < tol:
                    ch.insert(0, p)
                elif np.linalg.norm(np.subtract(ch[0], p)) < tol:
                    ch.insert(0, q)
                else:
                    continue
                left.pop(k)
                grown = True
                break
        out.append(ch)
    return out
