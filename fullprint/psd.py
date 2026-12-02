"""A small Photoshop (PSD / PSB) layer reader: the layer tree and each pixel layer's RGBA, no psd-tools.

Enough for the print templates (fullprint/printfile.py): 8-bit RGB documents, raw / RLE / ZIP channels. A layer's
pixels are read on demand (`Psd.rgba`), every `stride`-th row and column: a 12000 px canvas at stride 4 is a quick
look, at stride 1 the print resolution. Saved without "maximize compatibility" a PSD has no composite image (the
merged view is white): `Psd.composite` stacks the visible layers instead (normal blending, layer opacity and mask)."""
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_BIG_KEYS = {"LMsk", "Lr16", "Lr32", "Layr", "Mt16", "Mt32", "Mtrn", "Alph", "FMsk", "lnk2", "FEid", "FXid", "PxSD",
             "cinf"}


@dataclass
class PsdLayer:
    name: str
    box: tuple[int, int, int, int]          # left, top, right, bottom (canvas px)
    opacity: float
    hidden: bool
    group: tuple[str, ...] = ()             # the folders it sits in, outermost first
    channels: list = field(default_factory=list)  # (id, offset of its data, length)
    mask_box: tuple[int, int, int, int] | None = None
    is_folder: bool = False


def _packbits(d: bytes) -> bytearray:
    out = bytearray()
    i, n = 0, len(d)
    while i < n:
        c = d[i]
        i += 1
        if c < 128:
            out += d[i:i + c + 1]
            i += c + 1
        elif c > 128:
            out += d[i:i + 1] * (257 - c)
            i += 1
    return out


class Psd:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            if f.read(4) != b"8BPS":
                raise ValueError(f"{self.path.name}: not a Photoshop file")
            ver = struct.unpack(">H", f.read(2))[0]
            f.read(6)
            ch, self.height, self.width, depth, mode = struct.unpack(">HIIHH", f.read(14))
            if depth != 8 or mode != 3:
                raise ValueError(f"{self.path.name}: only 8-bit RGB is read (depth {depth}, mode {mode})")
            self.big = ver == 2
            f.seek(struct.unpack(">I", f.read(4))[0], 1)
            f.seek(struct.unpack(">I", f.read(4))[0], 1)
            self._len(f)
            self._len(f)
            n = abs(struct.unpack(">h", f.read(2))[0])
            recs = [self._record(f) for _ in range(n)]
            for rec in recs:  # the channel data follow the records, in the same order
                chans = []
                for cid, ln in rec.channels:
                    chans.append((cid, f.tell(), ln))
                    f.seek(ln, 1)
                rec.channels = chans
        # the records run bottom to top; folders open on their "end" marker (read top-down they close it)
        self.layers: list[PsdLayer] = []
        stack: list[str] = []
        for rec in reversed(recs):
            kind = rec.__dict__.pop("_kind")
            if kind == 3:
                if stack:
                    stack.pop()
                continue
            rec.group = tuple(stack)
            if kind in (1, 2):
                rec.is_folder = True
                stack.append(rec.name)
            self.layers.append(rec)

    def _len(self, f) -> int:
        return struct.unpack(">Q" if self.big else ">I", f.read(8 if self.big else 4))[0]

    def _record(self, f) -> PsdLayer:
        t, l, b, r = struct.unpack(">iiii", f.read(16))
        nc = struct.unpack(">H", f.read(2))[0]
        chans = []
        for _ in range(nc):
            cid = struct.unpack(">h", f.read(2))[0]
            chans.append((cid, self._len(f)))
        f.read(8)  # signature, blend key
        op, _clip, flags, _ = f.read(4)
        end = f.tell() + 4 + struct.unpack(">I", f.read(4))[0]
        ml = struct.unpack(">I", f.read(4))[0]
        md = f.read(ml)
        f.seek(struct.unpack(">I", f.read(4))[0], 1)
        nl = f.read(1)[0]
        name = f.read(nl).decode("latin1")
        f.seek((4 - (nl + 1) % 4) % 4, 1)
        kind = 0
        while f.tell() < end - 12:
            f.read(4)
            key = f.read(4).decode("latin1")
            ln = struct.unpack(">Q" if self.big and key in _BIG_KEYS else ">I",
                               f.read(8 if self.big and key in _BIG_KEYS else 4))[0]
            d = f.read(ln)
            if key == "luni" and len(d) >= 4:
                c = struct.unpack(">I", d[:4])[0]
                name = d[4:4 + 2 * c].decode("utf-16-be")
            elif key == "lsct" and len(d) >= 4:
                kind = struct.unpack(">I", d[:4])[0]
        f.seek(end)
        mt = struct.unpack(">iiii", md[:16]) if ml >= 16 else None
        rec = PsdLayer(name, (l, t, r, b), op / 255, bool(flags & 2), channels=chans,
                       mask_box=(mt[1], mt[0], mt[3], mt[2]) if mt else None)
        rec.__dict__["_kind"] = kind
        return rec

    def find(self, name: str) -> PsdLayer:
        for layer in self.layers:
            if layer.name == name:
                return layer
        raise KeyError(name)

    def _channel(self, f, offset: int, length: int, h: int, w: int, stride: int) -> np.ndarray:
        f.seek(offset)
        comp = struct.unpack(">H", f.read(2))[0]
        if comp == 0:
            a = np.frombuffer(f.read(h * w), np.uint8).reshape(h, w)
            return a[::stride, ::stride]
        if comp == 1:
            cnt = np.frombuffer(f.read(h * (4 if self.big else 2)), ">u4" if self.big else ">u2").astype(np.int64)
            offs = np.concatenate([[0], np.cumsum(cnt)])
            data = f.read(int(offs[-1]))
            rows = []
            for y in range(0, h, stride):
                row = np.frombuffer(bytes(_packbits(data[offs[y]:offs[y + 1]])), np.uint8)[:w]
                if len(row) < w:
                    row = np.pad(row, (0, w - len(row)))
                rows.append(row[::stride])
            return np.stack(rows)
        raw = np.frombuffer(zlib.decompress(f.read(length - 2)), np.uint8).reshape(h, w)
        if comp == 3:  # zip with prediction: each row is deltas
            raw = np.cumsum(raw, axis=1, dtype=np.uint8)
        return raw[::stride, ::stride]

    def rgba(self, layer: PsdLayer | str, stride: int = 1) -> np.ndarray:
        """(h, w, 4) uint8 of the layer's box (every `stride`-th px); alpha = its transparency x opacity x mask."""
        if isinstance(layer, str):
            layer = self.find(layer)
        l, t, r, b = layer.box
        h, w = b - t, r - l
        if h <= 0 or w <= 0:
            return np.zeros((0, 0, 4), np.uint8)
        planes = {}
        with open(self.path, "rb") as f:
            for cid, off, ln in layer.channels:
                if cid == -2:
                    if not layer.mask_box:
                        continue
                    ml, mt, mr, mb = layer.mask_box
                    if (mr - ml, mb - mt) != (w, h):  # a mask of its own size: sampled into the layer's box below
                        m = self._channel(f, off, ln, mb - mt, mr - ml, 1)
                        full = np.zeros((h, w), np.uint8)
                        y0, x0 = max(mt - t, 0), max(ml - l, 0)
                        ys, xs = max(t - mt, 0), max(l - ml, 0)
                        hh, ww = min(h - y0, m.shape[0] - ys), min(w - x0, m.shape[1] - xs)
                        if hh > 0 and ww > 0:
                            full[y0:y0 + hh, x0:x0 + ww] = m[ys:ys + hh, xs:xs + ww]
                        planes[-2] = full[::stride, ::stride]
                        continue
                if cid in (-1, -2, 0, 1, 2):
                    planes[cid] = self._channel(f, off, ln, h, w, stride)
        shape = planes[0].shape if 0 in planes else (len(range(0, h, stride)), len(range(0, w, stride)))
        rgb = [planes.get(c, np.zeros(shape, np.uint8)) for c in (0, 1, 2)]
        a = planes.get(-1, np.full(shape, 255, np.uint8)).astype(np.float32) * layer.opacity
        if -2 in planes:
            a = a * planes[-2] / 255.0
        return np.dstack(rgb + [np.clip(a + 0.5, 0, 255).astype(np.uint8)])

    def composite(self, layers: list[PsdLayer], stride: int = 1, background=(255, 255, 255)) -> np.ndarray:
        """(H, W, 3) uint8: `layers` (bottom first) stacked over `background`, normal blending."""
        H, W = len(range(0, self.height, stride)), len(range(0, self.width, stride))
        out = np.empty((H, W, 3), np.uint8)  # blended a layer's box at a time: a full canvas in float is ~1 GB
        out[:] = background
        for layer in layers:
            px = self.rgba(layer, stride)
            if not px.size:
                continue
            l, t, _, _ = layer.box
            y0, x0 = round(t / stride), round(l / stride)  # off the stride grid: a sub-sample shift, not seen
            hh, ww = min(px.shape[0], H - y0), min(px.shape[1], W - x0)
            ys, xs = max(-y0, 0), max(-x0, 0)
            if hh - ys <= 0 or ww - xs <= 0:
                continue
            a = px[ys:hh, xs:ww, 3:].astype(np.float32) / 255
            sl = (slice(y0 + ys, y0 + hh), slice(x0 + xs, x0 + ww))
            out[sl] = (out[sl] * (1 - a) + px[ys:hh, xs:ww, :3] * a + 0.5).astype(np.uint8)
        return out
