"""AOP templates on disk, image sources and jobs: what the REST routes and the MCP tools both call.

- A template lives in `<root>/templates/<id>/`: template.json plus its files (the photo, mask / shading PNGs),
  copied there when it is created, so it never reads its sources again.
- An image source (a template's photo / PNG, a design's image) is a `data:` URL, an http(s) URL on a public host
  (no loopback / private address), or a path inside one of the read roots (none unless configured).
- A job runs in a small thread pool; its files are written under `<root>/jobs/<id>/` (the write root).
- Editing (segment, pieces, mesh, pins, seams, placement, shading, blocks) changes the template's draft;
  `publish` freezes the draft as version n under `<root>/templates/<id>/versions/<n>/` (locked); a render uses the
  latest published version unless it asks for `version: "draft"` (or a number)."""
import base64
import binascii
import hashlib
import io
import ipaddress
import json
import re
import shutil
import socket
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image
from pydantic import ValidationError

import cv2
import numpy as np

from fullprint import blocks as blockfile
from fullprint import capmodel, geometry, printfile, prompt_rules, segment
from fullprint import render as draw
from fullprint.template import CODES, Block, Layer, Pin, Placement, Png, Template, TriMesh, warnings

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
MAX_SOURCE_BYTES = 25 * 1024 * 1024
FETCH_TIMEOUT = 20
KEEP_JOBS = 200
CAP_MODEL = True  # a cap's crown / brim print through the posed solid (capmodel), not the mesh fit


def _carry(m: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """`m` outside `inside` replaced by its values from just inside (normalized convolution, near first)."""
    core = cv2.erode(inside.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    out = m.astype(np.float32).copy()
    todo = core < 0.5
    for sigma in (3.0, 8.0, 24.0):
        num = cv2.GaussianBlur(m * core, (0, 0), sigma)
        den = cv2.GaussianBlur(core, (0, 0), sigma)
        use = todo & (den > 1e-3)
        out[use] = num[use] / den[use]
        todo &= ~use
    return out


def _texture(shadow: np.ndarray, rgb: np.ndarray, garment: np.ndarray, sigma: float = 2.5) -> tuple[np.ndarray, float]:
    """shadow x the photo's fine detail (its luminance over its local mean inside the garment, sigma px): the knit and
    small creases of the real cloth, exactly where they are. Weighted by how bright the cloth is (a black hoodie's
    detail is mostly noise: k -> 0; at most 0.5), the factor kept within +-12%."""
    lum = segment.luminance_of(rgb)
    inside = (garment > 0.5).astype(np.float32)
    if inside.sum() < 100:
        return shadow, 0.0
    mean = cv2.GaussianBlur(lum * inside, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(inside, (0, 0), sigma), 1e-4)
    k = 0.5 * float(np.clip((np.median(lum[inside > 0]) - 0.12) / 0.25, 0, 1))  # at most half: a melange
    # tee's speckle is colour, not light, and at full strength it read as dirt on the print
    detail = np.clip(lum / np.maximum(mean, 1e-3), 0.88, 1.12) ** k
    return np.where(inside > 0, np.clip(shadow * detail, 0, 1), shadow).astype(np.float32), k


def checks_mod():
    from fullprint import checks
    return checks



def _flatter(old: dict, new: dict) -> bool:
    """A body edit that makes the print flatter (col_form up past the limit, or more than 0.03 over what it was)."""
    a = (old.get("col_form") or {}).get("ratio")
    b = (new.get("col_form") or {}).get("ratio")
    from fullprint import checks
    return a is not None and b is not None and b > max(a + 0.03, 0) and b > checks.COL_FORM_FAIL - 0.15


class AopError(Exception):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.message, self.status = message, status


def _public(host: str) -> None:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise AopError(f"cannot resolve {host}: {exc}")
    for info in infos:
        if not ipaddress.ip_address(info[4][0].split("%")[0]).is_global:
            raise AopError(f"{host} is not a public address")



def _split_fracs(fr, n: int, m: int):
    """Uneven lattice fractions `fr` (n + 1) after the lattice went to m lines (each cell split m / n ways); None:
    even, or the split is not whole."""
    if fr is None or m == n:
        return fr if m == n else None
    if m % n:
        return None
    k = m // n
    out = [fr[0]]
    for a, b in zip(fr, fr[1:]):
        out += [a + (b - a) * i / k for i in range(1, k + 1)]
    return out


def hood_cover(base: str, hood, mask) -> tuple:
    """(covered px, hood_neck applies) for a body piece next to the hood: the hood lies over F's / B's neckline, its
    edge there is no seam and is not measured. Only a front gets hood_neck (the neck drawn out to the hood's edge);
    a back under a hood lying down over it is just covered (gen0013 B: its top side was scored on the hood's edge)."""
    if base not in ("F", "B") or hood is None or hood.shape != mask.shape:
        return None, False
    near = cv2.dilate(hood.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    if (near & mask).sum() <= 50:
        return None, False
    return hood.astype(bool), base == "F"

UNDER_PIECES = ("L", "R", "cuff", "cuffL", "cuffR")  # pieces that can hang over a body's side (checks.under_front)
OCCLUDED_SLEEVES = ("L", "R")  # sleeves whose outline a hand / forearm in front cuts into (printfile.occluded_area)


class Service:
    def __init__(self, root: Path, read_roots: list[Path] | None = None, workers: int = 2, cache: int = 8):
        self.root = Path(root)
        self.read_roots = [Path(p).resolve() for p in (read_roots or [])]
        (self.root / "templates").mkdir(parents=True, exist_ok=True)
        (self.root / "jobs").mkdir(parents=True, exist_ok=True)
        self._prepared: OrderedDict[tuple, draw.Prepared] = OrderedDict()
        self._edit_locks: dict[str, threading.Lock] = {}
        self._designs: OrderedDict[str, Image.Image] = OrderedDict()
        self._cache = cache
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="aop")
        self._jobs: OrderedDict[str, dict] = OrderedDict()
        self._apply_connections()

    # --- sources ------------------------------------------------------------------------------------------------------------
    def read_bytes(self, src: str, base: Path | None = None) -> bytes:
        if not isinstance(src, str) or not src:
            raise AopError("an image source must be a non-empty string")
        if src.startswith("data:"):
            try:
                return base64.b64decode(src.split(",", 1)[1], validate=True)
            except (IndexError, binascii.Error, ValueError):
                raise AopError("a data URL must be base64: data:image/png;base64,...")
        if src.startswith("print-design:"):  # a design of the library: print-design:<id>
            return self.print_design_file(src.split(":", 1)[1]).read_bytes()
        if src.startswith("print-template:"):  # a print template's own picture: print-template:<kind>/<name>
            kind, _, name = src.split(":", 1)[1].partition("/")
            return self.print_template_file(kind, name).read_bytes()
        parsed = urlparse(src)
        if parsed.scheme in ("http", "https"):
            return self._download(src, parsed)
        if parsed.scheme and len(parsed.scheme) > 1:
            raise AopError(f"unsupported image source {parsed.scheme}:")
        return self._local(src, base).read_bytes()

    def _download(self, url: str, parsed) -> bytes:
        import requests

        if not parsed.hostname:
            raise AopError("an image URL needs a host")
        _public(parsed.hostname)
        try:
            with requests.get(url, stream=True, timeout=FETCH_TIMEOUT, allow_redirects=False) as resp:
                resp.raise_for_status()
                data = b""
                for chunk in resp.iter_content(64 * 1024):
                    data += chunk
                    if len(data) > MAX_SOURCE_BYTES:
                        raise AopError(f"{url}: over {MAX_SOURCE_BYTES // 1024 // 1024} MB")
        except requests.RequestException as exc:
            raise AopError(f"{url} could not be downloaded: {exc}")
        return data

    def _local(self, src: str, base: Path | None) -> Path:
        roots = ([base.resolve()] if base else []) + self.read_roots
        for root in roots:
            path = (root / src).resolve()
            if path.is_relative_to(root) and path.is_file():
                return path
        raise AopError(f"{src}: not found in the template or a read root" if roots else
                       f"{src}: local paths are off (no read root); send a data: or http(s) URL", 404)

    def read_image(self, src: str, base: Path | None = None) -> Image.Image:
        try:
            img = Image.open(io.BytesIO(self.read_bytes(src, base)))
            img.load()
            return img
        except (OSError, Image.DecompressionBombError) as exc:
            raise AopError(f"{src[:60]}: not an image ({exc})")

    def _design_reader(self, src: str) -> Image.Image:
        key = src if len(src) < 512 else f"{len(src)}:{hash(src)}"
        with self._lock:
            if key in self._designs:
                self._designs.move_to_end(key)
                return self._designs[key]
        img = self.read_image(src)
        with self._lock:
            self._designs[key] = img
            while len(self._designs) > 16:
                self._designs.popitem(last=False)
        return img

    # --- templates ----------------------------------------------------------------------------------------------------------
    def _dir(self, template_id: str) -> Path:
        if not ID_RE.fullmatch(template_id or ""):
            raise AopError("template not found", 404)
        d = self.root / "templates" / template_id
        if not (d / "template.json").is_file():
            raise AopError("template not found", 404)
        return d

    def create_template(self, body: dict, base: Path | None = None) -> dict:
        """{imageUrl, id?, name?} (a photo: segment it and add its pieces next) or {template: {...}} / the template
        itself. `base`: the folder a local template's relative paths are read from (the CLI's import)."""
        if not isinstance(body, dict):
            raise AopError("the body must be a JSON object")
        raw = body.get("template", body if "image" in body else None)
        if raw is None and body.get("imageUrl"):
            raw = {"image": body["imageUrl"], "layers": [], **{k: body[k] for k in ("id", "name", "unit", "pxPerUnit")
                                                               if body.get(k) is not None}}
        if raw is None:
            raise AopError("give imageUrl or template")
        try:
            t = Template.model_validate(raw)
        except ValidationError as exc:
            raise AopError(_errors(exc))
        template_id = t.id or uuid.uuid4().hex[:12]
        if not ID_RE.fullmatch(template_id):
            raise AopError("id: letters, digits, _ and -, up to 64")
        tmp = self.root / "templates" / f".{template_id}.{uuid.uuid4().hex[:6]}"
        tmp.mkdir(parents=True)
        try:
            photo = self.read_image(t.image, base)
            photo.convert("RGB").save(tmp / "image.png")
            t.image = "image.png"
            for i, layer in enumerate(t.layers):
                if isinstance(layer.mask, Png):
                    layer.mask = Png(png=self._copy_png(layer.mask.png, base, tmp, f"mask-{i}-{layer.piece}"))
            if isinstance(t.colorRegionMask, Png):
                t.colorRegionMask = Png(png=self._copy_png(t.colorRegionMask.png, base, tmp, "color-region"))
            if t.shading:
                t.shading = self._copy_png(t.shading, base, tmp, "shading")
            if t.highlight:
                t.highlight = self._copy_png(t.highlight, base, tmp, "highlight")
            t.id = template_id
            prep = draw.prepare(t, photo, lambda name: self.read_image(name, tmp))
            (tmp / "template.json").write_text(t.model_dump_json(exclude_none=True, indent=None))
            final = self.root / "templates" / template_id
            with self._lock:
                if final.exists():
                    shutil.rmtree(final)
                tmp.rename(final)
                self._forget(template_id)
                self._prepared[(template_id, "draft")] = prep
                self._trim()
        except ValueError as exc:  # a mesh outside the photo, a PNG of the wrong kind, ...
            shutil.rmtree(tmp, ignore_errors=True)
            raise AopError(str(exc)) from None
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return {"id": template_id, **draw.report(prep), "warnings": warnings(t, prep.size)}

    def _copy_png(self, src: str, base: Path | None, into: Path, name: str) -> str:
        self.read_image(src, base).save(into / f"{name}.png")
        return f"{name}.png"

    def _trim(self) -> None:
        while len(self._prepared) > self._cache:
            self._prepared.popitem(last=False)

    def _forget(self, template_id: str) -> None:
        for key in [k for k in self._prepared if k[0] == template_id]:
            del self._prepared[key]

    def template(self, template_id: str, version: str | int | None = "draft") -> dict:
        d = self._version_dir(template_id, version)
        out = json.loads((d / "template.json").read_text())
        out["versions"] = self._published(template_id)
        return out

    def list_templates(self) -> list[dict]:
        out = []
        for d in sorted((self.root / "templates").iterdir()):
            if d.name.startswith(".") or not (d / "template.json").is_file():
                continue
            t = json.loads((d / "template.json").read_text())
            pub = self._published(t["id"])
            pieces = [x["piece"] for x in t.get("layers", [])]
            out.append({"id": t["id"], "name": t.get("name", ""), "pieces": pieces,
                        "printKind": t.get("printKind") or printfile.guess_kind(pieces),
                        "published": pub[-1]["version"] if pub else None,
                        "created": (d / "image.png").stat().st_mtime if (d / "image.png").is_file() else 0,
                        "auto": self.auto_state(t["id"])})
        return sorted(out, key=lambda x: -x["created"])  # newest first: the list of runs

    def auto_state(self, template_id: str) -> dict | None:
        """The template's last automatic build (status running / done / failed, steps, score, error), kept on disk
        so the list of runs survives a restart (a build the restart cut is reported failed)."""
        f = self.root / "templates" / template_id / "auto.json"
        if not f.is_file():
            return None
        state = json.loads(f.read_text())
        if state.get("status") == "running" and state.get("job") not in self._jobs:
            state.update(status="failed", error="interrupted (the server restarted)")
        return state

    def _save_auto(self, template_id: str, state: dict) -> None:
        f = self.root / "templates" / template_id / "auto.json"
        f.write_text(json.dumps(state, ensure_ascii=False))

    def thumbnail(self, template_id: str, max_size: int) -> bytes:
        d = self._dir(template_id)
        img = self.read_image("original.png" if (d / "original.png").is_file() else "image.png", d).convert("RGB")
        img.thumbnail((max_size, max_size))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=82)
        return buf.getvalue()

    def _load(self, template_id: str, version="draft") -> tuple[Template, Path]:
        d = self._version_dir(template_id, version)
        return Template.model_validate_json((d / "template.json").read_text()), d

    def prepared(self, template_id: str, version: str | int | None = "draft") -> draw.Prepared:
        version = self._resolve_version(template_id, version)
        key = (template_id, str(version))
        with self._lock:
            if key in self._prepared:
                self._prepared.move_to_end(key)
                return self._prepared[key]
        t, d = self._load(template_id, version)
        try:
            prep = draw.prepare(t, self.read_image(t.image, d), lambda name: self.read_image(name, d))
        except ValueError as exc:
            raise AopError(str(exc)) from None
        with self._lock:
            self._prepared[key] = prep
            self._trim()
        return prep

    # --- versions -----------------------------------------------------------------------------------------------------------
    def _published(self, template_id: str) -> list[dict]:
        f = self.root / "templates" / template_id / "versions" / "index.json"
        return json.loads(f.read_text()) if f.is_file() else []

    def _resolve_version(self, template_id: str, version):
        """draft | n | None (= the latest published, else the draft)."""
        self._dir(template_id)
        if version in (None, "", "latest"):
            pub = self._published(template_id)
            return pub[-1]["version"] if pub else "draft"
        if version == "draft":
            return "draft"
        try:
            n = int(version)
        except (TypeError, ValueError):
            raise AopError("version: draft, latest or a published number")
        if not any(v["version"] == n for v in self._published(template_id)):
            raise AopError(f"version {n} is not published", 404)
        return n

    def _version_dir(self, template_id: str, version) -> Path:
        d = self._dir(template_id)
        v = self._resolve_version(template_id, version)
        return d if v == "draft" else d / "versions" / str(v)

    def publish(self, template_id: str, note: str = "") -> dict:
        """Freeze the draft as the next version (locked: later edits change the draft only)."""
        with self._edit_lock(template_id):
            t, d = self._load(template_id)
            if not t.printable():
                raise AopError("nothing to publish: no printable piece with a mesh")
            pub = self._published(template_id)
            n = (pub[-1]["version"] + 1) if pub else 1
            target = d / "versions" / str(n)
            target.mkdir(parents=True)
            for f in d.iterdir():
                if f.is_file():
                    shutil.copy2(f, target / f.name)
            entry = {"version": n, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note[:200]}
            (d / "versions" / "index.json").write_text(json.dumps(pub + [entry]))
            for f in target.iterdir():
                f.chmod(0o444)
        return {"id": template_id, **entry, "versions": pub + [entry]}

    # --- editing ------------------------------------------------------------------------------------------------------------
    def _edit_lock(self, template_id: str) -> threading.Lock:
        with self._lock:
            return self._edit_locks.setdefault(template_id, threading.Lock())

    def _edit(self, template_id: str, fn) -> dict:
        """Apply `fn(t, dir) -> extra` to the draft, check it, save it, answer the report (+ extra)."""
        with self._edit_lock(template_id):
            t, d = self._load(template_id)
            try:
                extra = fn(t, d) or {}
                t = Template.model_validate(t.model_dump())
            except ValidationError as exc:
                raise AopError(_errors(exc)) from None
            except (ValueError, KeyError) as exc:
                raise AopError(str(exc).strip("'\"")) from None
            try:
                prep = draw.prepare(t, self.read_image(t.image, d), lambda name: self.read_image(name, d))
            except ValueError as exc:
                raise AopError(str(exc)) from None
            (d / "template.json").write_text(t.model_dump_json(exclude_none=True, indent=None))
            with self._lock:
                self._forget(template_id)
                self._prepared[(template_id, "draft")] = prep
                self._trim()
        return {"id": template_id, **draw.report(prep), "warnings": warnings(t, prep.size), **extra}

    def update_template(self, template_id: str, fields: dict) -> dict:
        allowed = {"name", "unit", "pxPerUnit", "sizes", "displacement", "shadingStrength", "shadingRef", "edgeFix",
                   "printKind"}
        if fields.get("printKind") is not None and not printfile.load_spec(self.root, str(fields["printKind"])):
            raise AopError(f"printKind: no print template {fields['printKind']!r}")
        bad = set(fields) - allowed
        if bad:
            raise AopError(f"cannot set {sorted(bad)} (allowed: {sorted(allowed)})")

        def fn(t, d):
            for k, v in fields.items():
                setattr(t, k, v)
        return self._edit(template_id, fn)

    def segment(self, template_id: str, rect=None, include=None, exclude=None, exclude_skin: bool = True,
                seeds=None) -> dict:
        """The garment vs the background (GrabCut), saved as the template's garment region. `seeds`: rough piece
        outlines (the auto build's)."""
        def fn(t, d):
            rgb = np.asarray(self.read_image(t.image, d).convert("RGB"))
            try:
                mask = segment.garment(rgb, rect, include, exclude, exclude_skin, seeds=seeds)
            except ValueError as exc:
                raise AopError(str(exc)) from None
            Image.fromarray((mask * 255).astype(np.uint8)).save(d / "garment.png")
            t.colorRegionMask = Png(png="garment.png")
            return {"garment_px": int((mask > 0.5).sum())}
        return self._edit(template_id, fn)

    def extract_shading(self, template_id: str, strength: float = 1.0, base_percentile: float = 99.0,
                        source: str = "image") -> dict:
        """Shadow (multiply) + highlight (screen) maps from the photo's garment, for any garment colour.
        source = white: read from the white photo of the automatic build (white.png, its own garment
        garment_white.png), then carried outward over the template's garment where the two outlines differ (the
        image model's white garment can be a few px slimmer than the real one)."""
        if not 0 <= strength <= 4 or not 5 <= base_percentile <= 99:
            raise AopError("strength 0..4, base_percentile 5..99")
        if source not in ("image", "white", "mix"):
            raise AopError("source: image, white or mix")

        def fn(t, d):
            rgb = np.asarray(self.read_image(t.image, d).convert("RGB"))
            garment = self._garment(t, d, rgb)
            if source in ("white", "mix") and (d / "white.png").is_file() and (d / "garment_white.png").is_file():
                size = (rgb.shape[1], rgb.shape[0])
                white = np.asarray(Image.open(d / "white.png").convert("RGB").resize(size, Image.LANCZOS))
                gw = np.asarray(Image.open(d / "garment_white.png").convert("L").resize(size), np.float32) / 255
                shadow, highlight, info = segment.shading(white, gw, strength, base_percentile)
                shadow, highlight = (_carry(m, gw > 0.9) for m in (shadow, highlight))
                info["source"] = "white"
                if source == "mix":  # the photo's own fine texture on the white photo's folds
                    shadow, k = _texture(shadow, rgb, garment)
                    info.update(source="mix", texture=round(k, 3))
            else:
                shadow, highlight, info = segment.shading(rgb, garment, strength, base_percentile)
                info["source"] = "image"
            Image.fromarray((shadow * 255 + 0.5).astype(np.uint8)).save(d / "shading.png")
            Image.fromarray((highlight * 255 + 0.5).astype(np.uint8)).save(d / "highlight.png")
            t.shading, t.highlight = "shading.png", "highlight.png"
            return {"shading": info}
        return self._edit(template_id, fn)

    def _garment(self, t: Template, d: Path, rgb: np.ndarray) -> np.ndarray:
        if isinstance(t.colorRegionMask, Png):
            img = self.read_image(t.colorRegionMask.png, d).convert("L").resize((rgb.shape[1], rgb.shape[0]))
            return np.asarray(img, np.float32) / 255
        prep = draw.prepare(t, Image.fromarray(rgb), lambda name: self.read_image(name, d))
        if not (prep.garment > 0.5).any():
            raise AopError("no garment region yet: run segment first")
        return prep.garment

    def _snap(self, t: Template, d: Path, polygon, radius: float) -> list:
        rgb = np.asarray(self.read_image(t.image, d).convert("RGB"))
        garment = None
        if isinstance(t.colorRegionMask, Png):
            garment = np.asarray(self.read_image(t.colorRegionMask.png, d).convert("L").resize(
                (rgb.shape[1], rgb.shape[0])), np.float32) / 255
        return geometry.snap(polygon, geometry.edge_map(rgb, garment), radius=radius)

    def add_piece(self, template_id: str, body: dict) -> dict:
        """{piece, code?, polygon, printable?, z?, snap?, snapRadius?, density?}: a printable piece gets its mesh
        at once (density px, default 24)."""
        piece = body.get("piece") or body.get("code")
        polygon = body.get("polygon")
        if not piece or not polygon:
            raise AopError("piece and polygon are required")
        code = body.get("code")
        if code is not None and code not in CODES:
            raise AopError(f"code: one of {list(CODES)}")

        def fn(t, d):
            if any(layer.piece == piece for layer in t.layers):
                raise AopError(f"piece {piece} exists: PATCH it", 409)
            poly = self._snap(t, d, polygon, float(body.get("snapRadius", 10))) if body.get("snap") else polygon
            printable = bool(body.get("printable", code not in ("collar", "cuff", "hem")))
            layer = Layer(piece=piece, code=code, printable=printable, z=body.get("z"), mask=[tuple(p) for p in poly])
            if printable:
                layer.mesh = geometry.build_mesh(poly, float(body.get("density", 24)), t.pxPerUnit)
            t.layers.append(layer)
            return {"piece": piece, "polygon": layer.mask}
        return self._edit(template_id, fn)

    def update_piece(self, template_id: str, piece: str, body: dict) -> dict:
        """{polygon?, snap?, snapRadius?, printable?, z?, code?, anchorOutline?, density?}. A new outline rebuilds
        the mesh (pins kept and solved again; its seams dropped: link them again)."""
        allowed = {"polygon", "snap", "snapRadius", "printable", "z", "code", "anchorOutline", "density"}
        bad = set(body) - allowed
        if bad:
            raise AopError(f"cannot set {sorted(bad)} (allowed: {sorted(allowed)})")

        def fn(t, d):
            layer = self._layer(t, piece)
            extra = {}
            if "code" in body:
                if body["code"] not in CODES:
                    raise AopError(f"code: one of {list(CODES)}")
                layer.code = body["code"]
            if "z" in body:
                layer.z = body["z"]
            if "anchorOutline" in body:
                layer.anchorOutline = bool(body["anchorOutline"])
            if "printable" in body:
                layer.printable = bool(body["printable"])
            rebuild = "polygon" in body or "density" in body or (layer.printable and layer.mesh is None)
            design_outline = None
            if "polygon" in body:
                poly = body["polygon"]
                if body.get("snap"):
                    poly = self._snap(t, d, poly, float(body.get("snapRadius", 10)))
                if isinstance(layer.mask, Png):
                    # a pixel-map piece keeps its pixels (they say where the cloth is): the polygon is the outline the
                    # design is fitted to - it bends the design, it does not move the piece's edge
                    design_outline = [tuple(p) for p in poly]
                    extra["design_outline"] = design_outline
                else:
                    layer.mask = [tuple(p) for p in poly]
                    extra["polygon"] = layer.mask
            if rebuild and layer.printable and layer.mask is not None:
                density = float(body.get("density", layer.mesh.density if isinstance(layer.mesh, TriMesh) else 24))
                layer.mesh = geometry.build_mesh(design_outline or self._outline(layer, t, d), density, t.pxPerUnit)
                dropped = [f"{s.a}-{s.b}" for s in t.seams if piece in (s.a, s.b)]
                t.seams = [s for s in t.seams if piece not in (s.a, s.b)]
                if dropped:
                    extra["seams_dropped"] = dropped
                if layer.pins:
                    geometry.solve(t, [piece])
            return extra
        return self._edit(template_id, fn)

    def _outline(self, layer: Layer, t: Template, d: Path) -> list:
        """The piece's outline polygon: its own, or the main part of its painted mask."""
        if isinstance(layer.mask, list):
            return layer.mask
        from fullprint.auto import outline_of
        img = self.read_image(layer.mask.png, d).convert("L")
        poly = outline_of((np.asarray(img) > 127).astype(np.uint8), 50)
        if poly is None:
            raise AopError(f"piece {layer.piece}: its mask is empty")
        return poly

    def delete_piece(self, template_id: str, piece: str) -> dict:
        def fn(t, d):
            self._layer(t, piece)
            t.layers = [layer for layer in t.layers if layer.piece != piece]
            t.seams = [s for s in t.seams if piece not in (s.a, s.b)]
        return self._edit(template_id, fn)

    def build_mesh(self, template_id: str, piece: str, density: float = 24) -> dict:
        def fn(t, d):
            layer = self._layer(t, piece)
            if layer.mask is None:
                raise AopError(f"piece {piece} has no outline polygon")
            layer.mesh = geometry.build_mesh(self._outline(layer, t, d), float(density), t.pxPerUnit)
            layer.printable = True
            dropped = [f"{s.a}-{s.b}" for s in t.seams if piece in (s.a, s.b)]
            t.seams = [s for s in t.seams if piece not in (s.a, s.b)]
            if layer.pins:
                geometry.solve(t, [piece])
            return {"vertices": len(layer.mesh.base), "triangles": len(layer.mesh.triangles),
                    **({"seams_dropped": dropped} if dropped else {})}
        return self._edit(template_id, fn)

    def set_pins(self, template_id: str, piece: str, pins: list, anchor_outline: bool | None = None) -> dict:
        """Replace the piece's pins [{src: [u, v] piece uv, dst: [x, y] photo px}] and solve (ARAP), jointly with the
        pieces seamed to it."""
        if not isinstance(pins, list) or len(pins) > 200:
            raise AopError("pins: a list of up to 200 {src: [u, v], dst: [x, y]}")

        def fn(t, d):
            layer = self._layer(t, piece)
            if not isinstance(layer.mesh, TriMesh):
                raise AopError(f"piece {piece}: build its mesh first (mesh_build)")
            parsed = [Pin.model_validate(p) for p in pins]
            for p in parsed:
                if not all(-0.1 <= v <= 1.1 for v in p.src):
                    raise AopError("pin src: piece uv 0..1")
            layer.pins = parsed
            if anchor_outline is not None:
                layer.anchorOutline = bool(anchor_outline)
            t0 = time.perf_counter()
            solved = geometry.solve(t, [piece])
            return {"solved": solved, "solve_ms": round((time.perf_counter() - t0) * 1000, 1)}
        return self._edit(template_id, fn)

    def link_seam(self, template_id: str, a: str, b: str, tol: float | None = None, between=None) -> dict:
        """Link the shared edge of pieces a and b (optionally only `between` two photo points: the seam's ends)."""
        def fn(t, d):
            self._layer(t, a)
            self._layer(t, b)
            link = geometry.link_seam(t, a, b, tol, between)
            return {"seam": {"a": a, "b": b, "pairs": len(link.pairs)}}
        return self._edit(template_id, fn)

    def unlink_seam(self, template_id: str, a: str, b: str) -> dict:
        def fn(t, d):
            t.seams = [s for s in t.seams if {s.a, s.b} != {a, b}]
        return self._edit(template_id, fn)

    def set_placement(self, template_id: str, piece: str, body: dict) -> dict:
        """{rotate?, scale?, offset?, grain?}: the piece on the design canvas (sets the pattern direction)."""
        def fn(t, d):
            layer = self._layer(t, piece)
            cur = layer.placement.model_dump()
            cur.update({k: body[k] for k in ("rotate", "scale", "offset") if k in body})
            layer.placement = Placement.model_validate(cur)
            if "grain" in body:
                layer.grain = float(body["grain"])
        return self._edit(template_id, fn)

    def put_block(self, template_id: str, piece: str, size: str, body: dict) -> dict:
        """{svg | dxf (text or data URL), unit? (of the file; default its own or mm), bleed? (template units),
        notches? [[[x, y], [x, y]]] in the file's units}: the piece's real pattern block for `size`."""
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", size or ""):
            raise AopError("size: letters, digits, _ and -")
        kind = "svg" if body.get("svg") else "dxf" if body.get("dxf") else None
        if kind is None:
            raise AopError("give svg or dxf")
        text = body[kind]
        if text.startswith("data:"):
            text = self.read_bytes(text).decode("utf-8", "replace")

        def fn(t, d):
            layer = self._layer(t, piece)
            try:
                parsed = blockfile.parse(text, kind, body.get("unit"), t.unit)
            except blockfile.BlockError as exc:
                raise AopError(str(exc)) from None
            notches = parsed["notches"]
            if body.get("notches"):
                k = blockfile.TO_MM[body.get("unit") or "mm"] / blockfile.TO_MM.get(t.unit, 10.0)
                notches = [[[x * k, y * k] for x, y in n] for n in body["notches"]]
            name = f"block-{piece}-{size}.{kind}"
            (d / name).write_text(text)
            layer.blocks[size] = Block(cut=[tuple(p) for p in parsed["cut"]], notches=[tuple(map(tuple, n))
                                                                                        for n in notches],
                                       bleed=float(body.get("bleed", 0)), source=name)
            cut = np.asarray(parsed["cut"])
            return {"block": {"piece": piece, "size": size, "points": len(cut), "notches": len(notches),
                              "width": round(float(np.ptp(cut[:, 0])), 3), "height": round(float(np.ptp(cut[:, 1])), 3),
                              "unit": t.unit}}
        return self._edit(template_id, fn)

    def delete_block(self, template_id: str, piece: str, size: str) -> dict:
        def fn(t, d):
            layer = self._layer(t, piece)
            if size not in layer.blocks:
                raise AopError("block not found", 404)
            del layer.blocks[size]
        return self._edit(template_id, fn)

    @staticmethod
    def _layer(t: Template, piece: str) -> Layer:
        try:
            return t.layer(piece)
        except KeyError:
            raise AopError(f"piece {piece} not found", 404) from None

    def locate(self, template_id: str, x: float, y: float) -> dict:
        """The front-most printable piece at photo pixel (x, y) and its piece uv there (a pin's src)."""
        prep = self.prepared(template_id)
        xi, yi = int(round(x)), int(round(y))
        for layer, lm in reversed(list(zip(prep.layers, prep.maps))):
            x0, y0, x1, y1 = lm.box
            if not (x0 <= xi < x1 and y0 <= yi < y1) or lm.uv is None:
                continue
            if lm.alpha[yi - y0, xi - x0] < 0.5:
                if layer.printable or lm.alpha[yi - y0, xi - x0] > 0:
                    continue
                continue
            uv = lm.uv[yi - y0, xi - x0]
            if np.isnan(uv).any():
                continue
            return {"piece": layer.piece, "uv": [round(float(uv[0]), 5), round(float(uv[1]), 5)], "x": x, "y": y}
        return {"piece": None, "x": x, "y": y}

    # --- renders ------------------------------------------------------------------------------------------------------------
    def preview(self, template_id: str, overlay: str = "checker", max_size: int | None = None,
                version="draft") -> bytes:
        prep = self.prepared(template_id, version)
        if overlay in ("checker", "checker+grid") and not prep.template.printable():
            raise AopError("the template has no printable piece with a mesh yet (overlay=masks / garment show what "
                           "it has)")
        try:
            return draw.png(draw.preview(prep, overlay, max_size))
        except draw.DesignError as exc:
            raise AopError(str(exc))

    def render(self, req: dict) -> tuple[bytes, float]:
        """(PNG, ms of the render itself)."""
        prep, design = self._request(req)
        displace = req.get("displace")
        if displace is not None and not 0 <= float(displace) <= 20:
            raise AopError("displace: 0..20 px")
        try:
            img, ms = draw.render(prep, design, self._design_reader, req.get("color"), _max_size(req),
                                  None if displace is None else float(displace))
        except draw.DesignError as exc:
            raise AopError(str(exc))
        return draw.png(img), ms

    def render_version(self, req: dict):
        return self._resolve_version(str(req.get("templateId")), req.get("version"))

    def print_files(self, req: dict, job_id: str) -> dict:
        prep, design = self._request(req)
        out = self.root / "jobs" / job_id
        out.mkdir(parents=True, exist_ok=True)
        dpi = float(req.get("dpi", 150))
        if design.get("mode") == "printFile":  # the template's own pieces, cut from the design: not from the photo
            return {**self._print_template_files(prep, design, out), "version": str(self.render_version(req))}
        try:
            files = draw.print_files(prep, design, self._design_reader, req.get("size"), dpi)
        except draw.DesignError as exc:
            raise AopError(str(exc))
        listed = []
        for f in files:
            name = f"{f.piece}{'-' + req['size'] if req.get('size') else ''}.png"
            f.image.save(out / name, dpi=(dpi, dpi))
            item = {"piece": f.piece, "name": name, "width": f.image.width, "height": f.image.height, "shape": f.shape}
            if f.cutline_svg:
                (out / name.replace(".png", "-cutline.svg")).write_text(f.cutline_svg)
                item["cutline"] = name.replace(".png", "-cutline.svg")
            listed.append(item)
        return {"files": listed, "version": str(self.render_version(req))}

    def _print_template_files(self, prep: draw.Prepared, design: dict, out: Path) -> dict:
        """printFile: the whole design (canvas.png, what a printer of this template takes) and each piece the photo
        has, cut from it by the template's cut line at the design's own resolution (printfile.piece_files)."""
        t = prep.template
        pieces = [layer.piece for layer in t.printable()]
        kind = design.get("kind") or t.printKind or printfile.guess_kind(pieces)
        spec = self.print_template(kind)
        img = Image.open(io.BytesIO(self.read_bytes(str(design.get("image") or "")))).convert("RGBA")
        img.save(out / "canvas.png")
        listed = [{"piece": None, "name": "canvas.png", "width": img.width, "height": img.height,
                   "shape": f"the whole {kind} print template canvas"}]
        for piece, tile, box in printfile.piece_files(spec, img, pieces):
            name = f"{piece}.png"
            tile.save(out / name)
            listed.append({"piece": piece, "name": name, "width": tile.width, "height": tile.height,
                           "shape": f"print template {kind}: the piece's cut line", "canvas_box": box})
        return {"files": listed}

    def _request(self, req: dict) -> tuple[draw.Prepared, dict]:
        if not isinstance(req, dict):
            raise AopError("the body must be a JSON object")
        if not req.get("templateId"):
            raise AopError("templateId is required")
        design = req.get("design")
        if not isinstance(design, dict):
            raise AopError("design: {mode: pattern | artwork | perPiece | printFile | checker, ...}")
        prep = self.prepared(str(req["templateId"]), req.get("version"))
        if design.get("mode") == "printFile" and not design.get("crops"):  # the server's own fit (else the boxes given)
            design = {**design, **self._print_crops(prep.template, design.get("kind"), prep)}
        return prep, design

    # --- print templates (print-templates/<kind>: a printer's flat layout, one design image for all the pieces) -------
    def print_templates(self) -> list[dict]:
        return [{"kind": s["kind"], "name": s.get("name") or printfile.KIND_NAMES.get(s["kind"], s["kind"]),
                 "canvas": s["canvas"], "files": s.get("files", [])} for s in printfile.list_specs(self.root)]

    def print_template(self, kind: str) -> dict:
        spec = printfile.load_spec(self.root, kind) if kind.isidentifier() else None
        if not spec:
            raise AopError(f"no print template {kind!r}", 404)
        return spec

    def print_template_file(self, kind: str, name: str) -> Path:
        spec = self.print_template(kind)
        if name == printfile.NUMBERED:  # made from the spec on first use
            return printfile.numbered_design(self.root / "print-templates" / kind, spec)
        if name not in spec.get("files", []):
            raise AopError("file not found", 404)
        return self.root / "print-templates" / kind / name

    def print_designs(self, kind: str | None = None) -> list[dict]:
        return printfile.list_designs(self.root, kind)

    def add_print_design(self, body: dict) -> dict:
        """{kind, name?, image: a data / http URL of the whole canvas}: a design into the library. Or {kind, name?,
        pieces: {slot: image | null}, place?: {slot: {x, y, s, r}}, replaces?: id}: one image per piece
        (printfile.design_slots), each laid in its box (printfile.place_image), composed on the canvas; with `replaces` the pieces not sent are kept from that design (null drops one), which then goes (the
        new design has a new id, so nothing renders a stale copy)."""
        kind = str(body.get("kind") or "")
        spec = self.print_template(kind)
        if isinstance(body.get("pieces"), dict):
            return self._compose_print_design(kind, spec, body)
        if not body.get("image"):
            raise AopError("image is required")
        img = self.read_image(str(body["image"]))
        W, H = spec["canvas"]
        if abs(img.width / img.height / (W / H) - 1) > 0.03:
            raise AopError(f"the design must have the template's shape ({W}x{H}); it is {img.width}x{img.height}")
        return printfile.save_design(self.root, kind, str(body.get("name") or "")[:80], img)

    def _compose_print_design(self, kind: str, spec: dict, body: dict) -> dict:
        slots = printfile.design_slots(spec)
        old = str(body.get("replaces") or "")
        images, place = {}, {}
        if old:
            meta = next((m for m in printfile.list_designs(self.root) if m["id"] == old), None)
            if meta is None:
                raise AopError("the design to replace is not found", 404)
            place.update(meta.get("place") or {})
            for slot in meta.get("pieces") or []:
                f = printfile.design_piece_file(self.root, old, slot)
                if f and slot in slots:
                    images[slot] = Image.open(f).convert("RGB")
        for slot, src in body["pieces"].items():
            if slot not in slots:
                raise AopError(f"no piece {slot!r} on the template {kind!r} (it has: {', '.join(slots)})")
            if src:
                images[slot] = self.read_image(str(src)).convert("RGB")
            else:
                images.pop(slot, None)
        if not images:
            raise AopError("give an image for at least one piece")
        for slot, p in (body.get("place") or {}).items():
            if slot in slots and isinstance(p, dict):
                x, y, s, r = printfile._place(p)
                place[slot] = {"x": x, "y": y, "s": s, "r": r}
        name = str(body.get("name") or "")[:80]
        meta = printfile.save_design(self.root, kind, name, printfile.compose_design(spec, images, place),
                                     pieces=images, place=place)
        if old:
            printfile.delete_design(self.root, old)
        return meta

    def print_design_slots(self, kind: str) -> dict:
        spec = self.print_template(kind)
        return {"kind": kind, "canvas": spec["canvas"], "slots": printfile.design_slots(spec)}

    def print_design_piece(self, design_id: str, slot: str) -> Path:
        f = printfile.design_piece_file(self.root, design_id, slot)
        if not f:
            raise AopError("not found", 404)
        return f

    def delete_print_design(self, design_id: str) -> dict:
        if not printfile.delete_design(self.root, design_id):
            raise AopError("design not found", 404)
        return {"deleted": design_id}

    def print_design_file(self, design_id: str, small: bool = False) -> Path:
        f = printfile.design_file(self.root, design_id, small)
        if not f:
            raise AopError("design not found", 404)
        return f

    @staticmethod
    def _piece_masks(prep: draw.Prepared) -> dict:
        """{piece: (H, W) bool} every piece's mask in the photo."""
        h, w = prep.photo.shape[:2]
        full = {}
        for lm in prep.maps:
            x0, y0, x1, y1 = lm.box
            a = np.zeros((h, w), bool)
            a[y0:y1, x0:x1] = lm.alpha > 0.5
            full[lm.piece] = full.get(lm.piece, np.zeros((h, w), bool)) | a
        return full

    @staticmethod
    def _band_masks(prep: draw.Prepared, piece: str):
        """(mask, rest of the garment) photo-sized bool maps for a band piece's fit (printfile.band_grid): a cuff's
        rest is the sleeves (its seam), a collar's / hem's every other piece."""
        h, w = prep.photo.shape[:2]
        full = {}
        for lm in prep.maps:
            x0, y0, x1, y1 = lm.box
            a = np.zeros((h, w), bool)
            a[y0:y1, x0:x1] = lm.alpha > 0.5
            full[lm.piece] = full.get(lm.piece, np.zeros((h, w), bool)) | a
        if piece not in full:
            return None
        from fullprint.pixels import bridge_mask
        anyp = np.zeros((h, w), bool)
        for a in full.values():
            anyp |= a
        mine = bridge_mask(full[piece], ~anyp)  # a band cut across by a necklace is one band
        base = printfile._base(piece)
        rest = np.zeros((h, w), bool)
        for p, a in full.items():
            if p != piece and (base != "cuff" or printfile._base(p) in ("L", "R")):
                rest |= a
        return mine, rest & ~mine

    def _print_crops(self, t, kind: str | None = None, prep: draw.Prepared | None = None) -> dict:
        """{kind, crops: {piece: [x, y, w, h]}, maps: {piece: (g, g, 2)}} as fractions of the canvas: each piece's box
        of the template and, for the body and sleeves, the fit of the template's seam outline onto the piece
        (printfile.fit_map, remembered by the piece's flat mesh)."""
        pieces = [layer.piece for layer in t.layers if layer.printable]
        kind = kind or t.printKind or printfile.guess_kind(pieces)
        spec = self.print_template(kind)
        W, H = spec["canvas"]
        crops = printfile.crops(spec, pieces)
        maps = {}
        _labs = []

        def labs():  # the panel map, read once when a sleeve's fit is not remembered yet
            if not _labs:
                try:
                    _labs.append(self.geo_labels(t.id) if t.id else None)
                except Exception:  # noqa: BLE001 - the fit falls back to the outline alone
                    _labs.append(None)
            return _labs[0]
        for layer in t.layers:
            if layer.piece not in crops or layer.mesh is None:
                continue
            g = layer.printGrid
            x, y, w, h = crops[layer.piece]
            if g is not None and g.kind == kind:  # fitted in step 3 (by hand or an agent)
                dpart = spec["pieces"].get(printfile.FIT_PART.get(layer.piece, ""), {}) \
                    if printfile._base(layer.piece) in printfile.DART_PIECES else {}
                gd = printfile.dart_box(dpart.get("polygon"), crops[layer.piece]) if dpart else None
                st = draw._memo("grid", [g.model_dump_json(), json.dumps(layer.mesh.model_dump(mode="json")), "shut1"],
                                lambda layer=layer, g=g, gd=gd: printfile.tri_map(
                                    g.points, g.st, g.tris, layer.mesh, grid=max(48, 3 * max(g.cols, g.rows)), dart=gd)
                                if g.tris else self._spaced(g.us, g.vs, printfile.grid_map,
                                    np.asarray(g.points), g.cols, g.rows, layer.mesh,
                                    grid=max(48, 3 * max(g.cols, g.rows)), dart=gd))
                maps[layer.piece] = (st * (w, h) + (x, y)) / (W, H)
                continue
            if prep is not None and printfile._base(layer.piece) in printfile.BAND_PIECES:  # laid along its strip
                band = self._band_masks(prep, layer.piece)
                if band is None:
                    continue
                cols, rows = printfile.BAND_GRID
                key = hashlib.md5(band[0].tobytes() + band[1].tobytes()).hexdigest()
                vs = printfile.visible_span(layer.piece, layer, t.layers)
                st = draw._memo("band", [kind, layer.piece, key, json.dumps(layer.mesh.model_dump(mode="json")), vs],
                                lambda layer=layer, band=band, vs=vs: self._band_map(layer, band, cols, rows, vs))
                if st is not False:
                    maps[layer.piece] = (st * (w, h) + (x, y)) / (W, H)
                continue
            cap = self._cap_piece(t, spec, layer.piece)
            if cap is not None:  # a cap's crown / brim: the posed solid (capmodel), no point-by-point fit
                part, pose = cap
                m = draw._memo("cap", [kind, layer.piece, json.dumps(pose, sort_keys=True),
                                       json.dumps(layer.mesh.model_dump(mode="json")), json.dumps(crops[layer.piece]),
                                       json.dumps(spec["pieces"].get(part), sort_keys=True), printfile.HARMONIC, 2],
                               lambda layer=layer, part=part, pose=pose: capmodel.piece_map(spec, part, pose, layer.mesh))
                maps[layer.piece] = m / (W, H)
                continue
            if layer.piece not in printfile.FIT_PIECES:
                continue
            bend = self._bend_points(t, kind, spec, layer.piece)
            # the visible half by the whole template's pieces (a back view: B and no F), as step 3's grid uses
            vs = printfile.visible_span(layer.piece, layer, t.layers)
            m = draw._memo("fit", [kind, layer.piece, json.dumps(getattr(layer.mesh, "rest", None)), json.dumps(crops[layer.piece]),
                                   json.dumps(spec["pieces"], sort_keys=True), vs, printfile.HARMONIC, 4,
                                   json.dumps(bend), printfile.SHOULDER_BY_ROW, printfile.BODY_CYL, printfile.HOOD_BACK_FREE, printfile.ARMPIT_LOW],
                           lambda layer=layer, bend=bend: printfile.fit_maps(
                               spec, [layer], crops, labs(), {layer.piece: bend} if bend else None,
                               context=t.layers).get(layer.piece, False))
            if m is not False:
                maps[layer.piece] = m / (W, H)
        # a cap front's V dart, sewn shut: the render snaps a point that falls in the notch onto its nearer side, so
        # the two sides meet on one seam (no strip of the notch's print between them)
        darts = {}
        for p in maps:
            if printfile._base(p) in printfile.DART_PIECES:
                d = printfile.dart_of((spec["pieces"].get(printfile.FIT_PART.get(p, p)) or {}).get("polygon") or [])
                if d is not None:
                    darts[p] = {**{k: np.asarray(d[k], float).tolist() for k in ("apex", "a", "b")}, "canvas": [W, H]}
        return {"kind": kind, "crops": {p: [x / W, y / H, w / W, h / H] for p, (x, y, w, h) in crops.items()},
                "maps": maps, "darts": darts}

    @staticmethod
    def _band_map(layer, band, cols: int, rows: int, vis=None):
        g = printfile.band_grid(band[0], band[1], cols, rows, printfile.BAND_ATTACH[printfile._base(layer.piece)],
                                printfile.BAND_VISIBLE.get(printfile._base(layer.piece), 1.0) if vis is None else vis,
                                printfile._base(layer.piece) == "cuff")
        return False if g is None else printfile.grid_map(g, cols, rows, layer.mesh)

    def template_print(self, template_id: str, kind: str | None = None) -> dict:
        """The print template of a mockup template (its own printKind, or guessed from its pieces) and where each of
        its pieces prints from (canvas px)."""
        t, _ = self._load(template_id)
        pieces = [layer.piece for layer in t.layers if layer.printable]
        kind = kind or t.printKind or printfile.guess_kind(pieces)
        spec = self.print_template(kind)
        return {"kind": kind, "chosen": t.printKind, "guessed": printfile.guess_kind(pieces), "spec": spec,
                "crops": printfile.crops(spec, pieces), "kinds": self.print_templates()}

    def _grid_layer(self, t, piece: str):
        layer = next((x for x in t.layers if x.piece == piece), None)
        if layer is None or layer.mesh is None or not layer.printable:
            raise AopError(f"no printable piece {piece!r} with a mesh", 404)
        return layer

    def print_grid(self, template_id: str, piece: str, cols: int | None = None, rows: int | None = None) -> dict:
        """Step 3's grid of one piece: {kind, piece, canvas, crop (canvas px), cols, rows, points (photo px of each
        template lattice node: the saved fit, else the machine's), auto (the machine's), saved}."""
        t, _ = self._load(template_id)
        layer = self._grid_layer(t, piece)
        pieces = [x.piece for x in t.layers if x.printable]
        kind = t.printKind or printfile.guess_kind(pieces)
        spec = self.print_template(kind)
        crops = printfile.crops(spec, pieces)
        if piece not in crops:
            raise AopError(f"piece {piece!r} has no box on the print template {kind!r}", 404)
        g = layer.printGrid if layer.printGrid is not None and layer.printGrid.kind == kind else None
        is_band = printfile._base(piece) in printfile.BAND_PIECES
        dc, dr = printfile.BAND_GRID if is_band else (30, 38) if piece in printfile.HARMONIC else (15, 19)
        cols = int(cols or (g.cols if g else dc))
        rows = int(rows or (g.rows if g else dr))
        if not (1 <= cols <= 80 and 1 <= rows <= 80):
            raise AopError("cols, rows: 1..80")
        side = printfile.FIT_PART.get(piece)
        band = self._band_masks(self.prepared(template_id), piece) if is_band else None
        cap = self._cap_piece(t, spec, piece)
        if cap is not None:  # the posed cap model's template nodes, projected
            auto = capmodel.piece_grid(spec, cap[0], cap[1], crops[piece], cols, rows, layer.mesh)
        else:
            auto = printfile.auto_grid(spec["pieces"].get(side) if side else None, crops[piece], layer.mesh, piece,
                                       cols, rows, band, vis=printfile.visible_span(piece, layer, t.layers),
                                       labels=self.geo_labels(template_id) if piece in printfile.HARMONIC else None,
                                       bend=self._bend_points(t, kind, spec, piece))
        saved = g is not None and (g.cols, g.rows) == (cols, rows)
        dart = None  # a cap front's V dart (canvas px): the editor draws the template with it sewn shut
        if printfile._base(piece) in printfile.DART_PIECES:
            d = printfile.dart_of((spec["pieces"].get(side or piece) or {}).get("polygon") or [])
            if d is not None:
                dart = {k: np.asarray(d[k], float).round(2).tolist() for k in ("apex", "a", "b")}
        tri = {"points": [list(p) for p in g.points], "st": [list(p) for p in g.st], "tris": [list(x) for x in g.tris]} \
            if saved and g.tris else None
        if tri:  # the checks and agent tools read the triangles sampled on the lattice; the editor reads `tri`
            pts = printfile.tri_lattice(g.points, g.st, g.tris, cols, rows).round(2).tolist()
        else:
            pts = [list(p) for p in g.points] if saved else auto.round(2).tolist()
        return {"kind": kind, "name": spec.get("name") or printfile.KIND_NAMES.get(kind, kind), "piece": piece,
                "canvas": spec["canvas"], "crop": crops[piece], "cols": cols, "rows": rows, "tri": tri,
                "piece_mesh": self._piece_tri_mesh(layer),
                "points": pts,
                "auto": auto.round(2).tolist(), "saved": saved, "dart": dart,
                "us": g.us if saved else None, "vs": g.vs if saved else None}

    PIECE_MESH_ACROSS = 12  # the step 3 editor's triangle mode: about this many triangles across the piece

    @classmethod
    def _piece_tri_mesh(cls, layer) -> dict | None:
        """The editor's triangle mode starts from a mesh fitted to the piece's outline, built as step 2's piece
        meshes are (geometry.build_mesh: the outline sampled, a hexagonal grid inside, Delaunay) but coarser, so
        each point is worth dragging (the editor then adds points where the grid bends): {points (photo px), tris}.
        None: the piece has no triangle mesh outline."""
        m = layer.mesh
        if getattr(m, "kind", None) != "tri" or len(m.boundary) < 3:
            return None
        poly = m.base_verts()[m.boundary]
        dens = float(np.clip(np.ptp(poly, 0).max() / cls.PIECE_MESH_ACROSS, 8, 400))
        # build_mesh keeps every outline vertex: the piece outline has one every few px, which crowded the edge
        # with points and fanned thin triangles out of them - simplified first (the corners stay)
        simp = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), max(1.5, dens * 0.08), True).reshape(-1, 2)
        if len(simp) >= 3:
            poly = simp.astype(np.float64)
        try:
            tm = geometry.build_mesh(poly, dens, 1.0)
        except Exception:  # noqa: BLE001 - the editor falls back to triangles over the template box
            return None
        # a ring of points one side out round the piece: the template's seam lies on or just past the piece's
        # edge, and with the mesh stopping at the edge the checks read it extrapolated (8-9 px off on F)
        out = cls._offset_ring(poly, dens * cls.PIECE_MESH_RIM, dens)
        if out is None:
            return {"points": [list(p) for p in tm.base], "tris": [list(t) for t in tm.triangles]}
        from scipy.spatial import Delaunay
        pts = np.vstack([np.asarray(tm.base, np.float64), out])
        tri = Delaunay(pts).simplices
        contour = out.astype(np.float32).reshape(-1, 1, 2)
        cent = pts[tri].mean(1)
        keep = np.array([cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0 for x, y in cent])
        tri = tri[keep]
        a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        tri = tri[np.abs(area) > 1e-6]
        area = area[np.abs(area) > 1e-6]
        tri = np.where((area < 0)[:, None], tri[:, [0, 2, 1]], tri)  # one orientation
        return {"points": np.round(pts, 2).tolist(), "tris": tri.tolist(), "outline": np.round(poly, 2).tolist()}

    PIECE_MESH_RIM = 1.0  # the ring round the piece, in mesh sides

    @staticmethod
    def _offset_ring(poly, dist: float, step: float):
        """The outline `poly` grown by `dist` px, resampled every `step` px; None if it does not come out whole."""
        poly = np.asarray(poly, np.float64)
        x0, y0 = poly.min(0) - dist - 4
        w, h = (np.ptp(poly, 0) + 2 * dist + 8).astype(int) + 1
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(poly - (x0, y0)).astype(np.int32)], 1)
        r = max(1, int(round(dist)))
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            return None
        c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float64) + (x0, y0)
        ring = geometry.densify(cv2.approxPolyDP(c.astype(np.float32).reshape(-1, 1, 2), max(1.5, step * 0.08),
                                                 True).reshape(-1, 2).astype(np.float64), step)
        keep = np.ones(len(ring), bool)
        for i in range(1, len(ring)):
            if np.linalg.norm(ring[i] - ring[i - 1]) < step * 0.25:
                keep[i] = False
        ring = ring[keep]
        return ring if len(ring) >= 3 else None

    @staticmethod
    def _spaced(us, vs, fn, *a, **kw):
        """fn(*a, **kw) with a saved grid's own column / row fractions (printfile.grid_spacing)."""
        with printfile.grid_spacing(us, vs):
            return fn(*a, **kw)

    def set_print_grid(self, template_id: str, piece: str, body: dict) -> dict:
        """{cols, rows, points} saves the piece's fit grid; {reset: true} drops it (the machine's fit again)."""
        def fn(t, d):
            layer = self._grid_layer(t, piece)
            if body.get("reset"):
                layer.printGrid = None
                return {"piece": piece, "saved": False}
            pieces = [x.piece for x in t.layers if x.printable]
            kind = t.printKind or printfile.guess_kind(pieces)
            from fullprint.template import PrintGrid
            fr = {k: [float(v) for v in body[k]] for k in ("us", "vs") if body.get(k) is not None}
            tri = body.get("tri") or ({"points": body.get("points"), "st": body.get("st"), "tris": body["tris"]}
                                      if body.get("tris") else None)
            pts = (tri or body).get("points") or []
            if tri:  # triangle mode
                fr = {"st": [(float(p[0]), float(p[1])) for p in tri.get("st") or []],
                      "tris": [tuple(int(i) for i in x) for x in tri["tris"]]}
            try:
                layer.printGrid = PrintGrid(kind=kind, cols=int(body.get("cols") or 0), rows=int(body.get("rows") or 0),
                                            points=[(float(p[0]), float(p[1])) for p in pts], **fr)
            except ValueError as exc:
                raise AopError(str(exc)) from None
            return {"piece": piece, "saved": True}
        return self._edit(template_id, fn)

    def grid_reset(self, template_id: str, piece: str) -> dict:
        """Drop the piece's saved grid (the render goes back to the machine's fit) and publish; grid_undo brings it
        back."""
        prev = self.print_grid(template_id, piece)
        if prev.get("saved"):
            f = self._grid_history(template_id, piece)
            hist = json.loads(f.read_text()) if f.is_file() else []
            hist.append({k: prev[k] for k in ("cols", "rows", "points", "saved")})
            f.write_text(json.dumps(hist[-30:]))
        out = self.set_print_grid(template_id, piece, {"reset": True})
        bf, data = self._bend_store(template_id)
        if (data.get(piece) or {}).get("labels"):  # the machine's fit itself: the bend labels go too (grid_undo: back)
            cur = data[piece]
            cur["history"] = (cur.get("history") or [])[-20:] + [cur["labels"]]
            cur["labels"] = []
            bf.write_text(json.dumps(data, ensure_ascii=False))
        self.publish(template_id, f"grid reset {piece}")
        return out

    def sleeve_view(self, template_id: str, piece: str, turn: float | str | None = None, span=None) -> dict:
        """How a sleeve (L / R) is turned in the photo, so the fit lays the right half of the flat sleeve on it:
        `turn` 0 / "front" (default), 0.5 / "3/4", 1 / "side" (outer side to the camera), 2 / "back", or `span`
        [lo, hi] as is; None for both: the default. Its grid and its cuff's are dropped (refit them: grid_auto)."""
        if piece not in ("L", "R"):
            raise AopError("piece: L or R")
        if span is None and turn is not None:
            t = printfile.SLEEVE_TURNS.get(turn) if isinstance(turn, str) else turn
            if t is None:
                raise AopError(f"turn: a number 0..2 or one of {list(printfile.SLEEVE_TURNS)}")
            span = printfile.sleeve_span(piece, t)

        def fn(t, d):
            layer = self._grid_layer(t, piece)
            layer.visibleSpan = None if span is None else (round(float(span[0]), 4), round(float(span[1]), 4))
            dropped = []
            for x in t.layers:
                if x.piece in (piece, "cuff" + piece) and x.printGrid is not None:
                    x.printGrid = None
                    dropped.append(x.piece)
            return {"piece": piece, "visibleSpan": printfile.visible_span(piece, layer, t.layers),
                    "grids_dropped": dropped}
        try:
            out = self._edit(template_id, fn)
        except ValidationError as exc:
            raise AopError(str(exc)) from None
        self.publish(template_id, f"sleeve view {piece}")
        return out

    # --- the three build steps, one at a time (fullprint/checks.py; the skill .claude/skills/fullprint-mockup) -------------
    # --- setup (who does what) and the agent run (fullprint/agent.py) ------------------------------------------------------
    def settings(self) -> dict:
        from fullprint import agent
        return agent.load(self.root)

    def set_settings(self, body: dict) -> dict:
        """The setup page's settings; `secrets` {gemini|openai|fal|anthropic: key, "" clears} go to secrets.json."""
        from fullprint import agent, connections
        body = dict(body or {})
        secrets = body.pop("secrets", None)
        try:
            if secrets is not None:
                if not isinstance(secrets, dict):
                    raise ValueError("secrets: {name: key}")
                connections.save(self.root, secrets)
            s = agent.save(self.root, body)
        except (ValueError, TypeError) as exc:
            raise AopError(str(exc)) from None
        self._apply_connections(s)
        return s

    def _apply_connections(self, s: dict | None = None) -> None:
        from fullprint import connections
        try:
            connections.apply(self.root, s or self.settings())
        except (OSError, ValueError):  # a broken settings file must not stop the server
            pass

    def settings_status(self) -> dict:
        from fullprint import agent, connections
        return {**agent.status(self.settings()), "keys": connections.public(self.root)}

    def settings_test(self, name: str) -> dict:
        """Try one connection (free): gemini | openai | fal | anthropic | codex | claude."""
        from fullprint import agent, connections
        if name == "claude":
            st = agent.status(self.settings())["claude"]
            if not st["path"]:
                return {"ok": False, "detail": "không tìm thấy lệnh claude"}
            a = st["auth"]
            return {"ok": bool(a.get("logged_in")),
                    "detail": f"{st['version']} · {a.get('method') or 'chưa đăng nhập'} · {a.get('config') or ''}"}
        try:
            return connections.test(name)
        except ValueError as exc:
            raise AopError(str(exc)) from None

    def _ai_client(self, provider: str):
        """The AI client of `provider` (checked: set up on this server); the setup page's image model / quality
        when it is the chosen provider."""
        from fullprint.ai import PROVIDERS, available, make_client
        if provider not in PROVIDERS:
            raise AopError(f"provider: one of {list(PROVIDERS)}")
        if not available().get(provider):
            raise AopError(f"provider {provider} is not set up on this server (API key / sign-in: setup page)")
        img = self.settings()["image"]
        if provider == img["provider"] and provider != "codex":
            return make_client(provider, img.get("model") or None, img.get("quality") or None)
        return make_client(provider)

    def agent_job(self, template_id: str, steps=None, pieces=None) -> dict:
        """The agent builds the template: steps (white, split, grid; default all) each by a `claude -p` run with the
        project skill, step 3 one run per piece. Needs agent.runner = claude-cli on the setup page."""
        from fullprint import agent
        s = self.settings()
        why = agent.runner_ready(s)
        if why:
            raise AopError(why, 409)
        if self.agent_state(template_id).get("status") == "running":
            raise AopError("an agent run is already going on this template", 409)
        bad = [x for x in steps or [] if x not in agent.STEPS]
        if bad:
            raise AopError(f"steps: {', '.join(agent.STEPS)}")
        return self.submit("agent", agent.AgentRun(self, template_id, s, steps or agent.STEPS, pieces), own_thread=True)

    def agent_state(self, template_id: str) -> dict:
        """agent.json; a run the server's restart cut (its job gone) is reported failed, not running for ever (it
        blocked every new run on the template: gen0043, 2026-12-10, after a --reload)."""
        f = self._dir(template_id) / "agent.json"
        if not f.is_file():
            return {"status": "none"}
        state = json.loads(f.read_text())
        if state.get("status") == "running" and state.get("job") not in self._jobs:
            state.update(status="failed", passed=False, error="interrupted (the server restarted)")
        return state

    def _step_job(self, template_id: str, kind: str, provider: str, run) -> dict:
        """A build step as a job, logged in auto.json like the whole build (the app shows it running)."""
        self._dir(template_id)
        client = self._ai_client(provider)

        def fn(job_id):
            from fullprint.auto import Auto
            job = self._jobs[job_id]
            job["progress"] = []
            state = {"status": "running", "job": job_id, "provider": provider, "started": time.time(), "steps": [],
                     "only": kind}
            self._save_auto(template_id, state)

            def log(step):
                job["progress"].append(step)
                state["steps"].append(step)
                self._save_auto(template_id, state)
            try:
                result = run(Auto(self, client, log=log))
            except Exception as exc:
                msg = exc.message if isinstance(exc, AopError) else str(exc)
                state.update(status="failed", error=msg[:300], finished=time.time())
                self._save_auto(template_id, state)
                if isinstance(exc, ValueError):
                    raise AopError(str(exc)) from None
                raise
            state.update(status="done", finished=time.time())
            self._save_auto(template_id, state)
            return result
        return self.submit(kind, fn)

    def step_white_job(self, template_id: str, provider: str | None = None, fresh: bool = False) -> dict:
        """Step 1 alone: the AI turns the garment into plain white fabric (white.png, the original kept as
        original.png). Then `white_check`. Codex is 0đ. fresh: draw anew (not the cached picture of the same ask)."""
        from fullprint.ai import codex
        provider = provider or self.settings()["image"]["provider"]

        def run(a):
            with codex.fresh(fresh):
                return a.run_white(template_id)
        return self._step_job(template_id, "white", provider, run)

    def step_split_job(self, template_id: str, provider: str | None = None, publish: bool = True,
                       fresh: bool = False, reuse_paint: bool = False) -> dict:
        """Step 2 alone: the AI paints the panel map over step 1's white photo (kept, not redone), the layers,
        pieces, meshes, seams, light are built (and published). Then `split_check`. reuse_paint: build again from
        the saved paint.png, no image call (after a change to the build / harness)."""
        d = self._dir(template_id)
        if not (d / "white.png").is_file():
            raise AopError("step 1 first: no white.png (step_white)", 409)
        from fullprint.auto import AUTO_OPTS
        provider = provider or self.settings()["image"]["provider"]
        from fullprint.ai import codex

        def run(a):
            with codex.fresh(fresh):
                return a.run_paint(template_id, publish, opts={**AUTO_OPTS, "reuse_white": True,
                                                               "reuse_paint": bool(reuse_paint)})
        return self._step_job(template_id, "split", provider, run)

    def _white_pair(self, template_id: str):
        t, d = self._load(template_id)
        if not (d / "white.png").is_file():
            raise AopError("no white.png yet (step_white)", 404)
        white = Image.open(d / "white.png").convert("RGB")
        src = d / "original.png" if (d / "original.png").is_file() else d / t.image
        original = np.asarray(Image.open(src).convert("RGB").resize(white.size, Image.LANCZOS))
        g = None
        if (d / "garment.png").is_file():
            g = np.asarray(Image.open(d / "garment.png").convert("L").resize(white.size)) > 127
        return original, np.asarray(white), g

    def white_check(self, template_id: str) -> dict:
        from fullprint import checks, pixels
        original, white, g = self._white_pair(template_id)
        _, d = self._load(template_id)
        lab = None
        if (d / "labels.png").is_file():
            lab = pixels.load_labels(d, (white.shape[1], white.shape[0]))
        return checks.white_check(original, white, g, lab)

    def white_view(self, template_id: str) -> bytes:
        from fullprint import checks
        return checks.white_view(*self._white_pair(template_id))

    def split_check(self, template_id: str, k: int = 12) -> dict:
        """Step 2's numbers: the worst spots (k boxes) and every flagged px of the whole map, per piece."""
        from fullprint import checks
        pixels, t, d, photo, lab = self._pix(template_id)
        g = (lab > 0).astype(np.float32)
        maps = pixels.defect_maps(photo, lab, g, self._skin_refs(t, d, photo), self._lines(d, lab.shape))
        mine = pixels.person_zone(d, lab)
        if mine is not None:  # where the person placed a border themselves, its placement is not judged
            for k_ in pixels.PERSON_KINDS:
                if k_ in maps:
                    maps[k_] = maps[k_] & ~mine
        found = pixels.issues(photo, lab, g, int(k), maps=maps)
        return checks.split_summary(found, lab, maps)

    def _grid_ctx(self, template_id: str, piece: str):
        """(grid {cols, rows, points, saved, auto}, piece mask, template seam (box fractions) or None, prep, info)."""
        from fullprint import checks
        g = self.print_grid(template_id, piece)
        prep = self.prepared(template_id)
        mask = self._piece_masks(prep).get(piece)
        if mask is None:
            raise AopError(f"piece {piece!r} has no mask in the photo", 404)
        side = printfile.FIT_PART.get(piece)
        spec = self.print_template(g["kind"])
        seam = checks.seam_st(spec["pieces"].get(side), g["crop"]) if side else None
        b = printfile._base(piece)
        t, _ = self._load(template_id)
        g["vis"] = printfile.visible_span(piece, next((x for x in t.layers if x.piece == piece), None), t.layers)
        # a cap's front: its V dart is sewn shut, its sides are no outline (checks.grid_check `dart`)
        g["dart"] = printfile.dart_of(seam) if b in printfile.DART_PIECES and seam is not None else None
        if g["dart"] is not None:  # sewn shut in canvas px (printfile.lattice_open), as the render does
            g["dart"]["wh"] = tuple(float(v) for v in g["crop"][2:4])
        # pieces sewn on top (a pocket on the body): the seam under them is out of sight, not measured
        front = [m for k, m in self._piece_masks(prep).items() if b in ("F", "B") and printfile._base(k) == "pocket"]
        g["covered"] = np.logical_or.reduce(front) if front else None
        # a front under a hood: the hood lies over the neckline, its edge is no seam (not measured; hood_neck instead).
        # A back under a hood lying down over it (a back view): the neckline is under the hood too, not measured
        # (gen0013 B: its top side scored against the hood's edge)
        hid, g["hood"] = hood_cover(b, self._piece_masks(prep).get("hood"), mask)
        if hid is not None:
            g["covered"] = hid if g["covered"] is None else (g["covered"] | hid)
        if b in printfile.CAP_PIECES + OCCLUDED_SLEEVES:  # fingers over a cap's brim, a hand over a folded arm's
            # sleeve (gen0027 L, the person's own grid: its hem "17 px off" the hand's edge): the seam runs on under them
            from fullprint.layers import NAMES
            layer = next((x for x in t.layers if x.piece == piece), None)
            try:
                lab = self.geo_labels(template_id)
                hid = printfile.occluded_area(layer.mesh, lab, NAMES.index(b) + 1, mask.shape) \
                    if layer is not None and layer.mesh is not None and lab.shape == mask.shape else None
            except Exception:  # noqa: BLE001 - no label map: nothing hidden known
                hid = None
            if hid is not None:
                g["covered"] = hid if g["covered"] is None else (g["covered"] | hid)
        # a body's side under a sleeve hanging over it (no traced stitch along that border: one piece lying over the
        # other, pixels.OCCLUSION_EDGES): the template's side seam running on under the sleeve is out of sight, not
        # off (gen0040 F, the person's grid: 13 px "off" under the L sleeve, scored 52)
        g["under"] = None
        if b in ("F", "B"):
            try:
                from fullprint.layers import NAMES
                lab = self.geo_labels(template_id)
                lines = self._lines(self._dir(template_id), lab.shape)
                if lines is not None and lines.any() and lab.shape == mask.shape:
                    g["under"] = checks.under_front(lab, lines, [NAMES.index(s) + 1 for s in UNDER_PIECES
                                                                 if s in NAMES])
            except Exception:  # noqa: BLE001 - no label map / stitches: nothing hidden known
                pass
        if b in ("F", "B", "L", "R"):  # an arm / a hand in front joining the piece's parts: the seam there is hidden
            from fullprint.auto import JOIN_SKIP, join_parts
            from fullprint.layers import NAMES
            try:
                lab = self.geo_labels(template_id)
                if lab.shape == mask.shape:
                    hid = join_parts(mask, lab, [NAMES.index(s) + 1 for s in JOIN_SKIP]).astype(bool) & ~mask
                    if hid.any():
                        g["covered"] = hid if g["covered"] is None else (g["covered"] | hid)
            except Exception:  # noqa: BLE001 - no label map: nothing hidden known
                pass
        return g, mask, seam, prep, spec

    def _grid_design(self, kind: str, spec: dict, crop) -> np.ndarray:
        """The piece's box of the template's numbered squares (the test design), small."""
        f = printfile.numbered_design(self.root / "print-templates" / kind, spec)
        img = draw._memo("numbered-im", [str(f), str(f.stat().st_mtime)], lambda: Image.open(f).convert("RGB"))
        W, H = spec["canvas"]
        k = img.width / W
        x, y, w, h = crop
        part = img.crop((round(x * k), round(y * k), round((x + w) * k), round((y + h) * k)))
        part.thumbnail((900, 900))
        return np.asarray(part)

    def grid_check(self, template_id: str, piece: str) -> dict:
        """Step 3, one piece: how its grid (saved, else the machine's) lays the template on it (checks.grid_check),
        and how the print itself comes out on the piece's pixels (`print`: checks.print_field - what renders: the
        saved grid, else the machine's fit through the piece's mesh)."""
        from fullprint import checks
        g, mask, seam, prep, _ = self._grid_ctx(template_id, piece)
        out = self._spaced(g.get("us"), g.get("vs"), checks.grid_check, g["points"], g["cols"], g["rows"], mask,
                           seam, g["vis"],
                                 covered=g.get("covered"), under=g.get("under"),
                                 body=printfile._base(piece) in ("F", "B"),
                                 hood=g.get("hood", False), box_wh=g["crop"][2:4], dart=g.get("dart"),
                                 front=printfile._base(piece) == "F")
        if printfile._base(piece) in checks.RIGID_TOL_PIECES and mask is not None and mask.any():
            xs = np.nonzero(mask.any(0))[0]  # a cap's stiff piece: the seam judged against its own size
            out["seam_tol"] = round(checks.RIGID_TOL * float(xs[-1] - xs[0] + 1), 1)
        try:
            out["print"] = self._print_field(template_id, piece, prep)
        except Exception as exc:  # noqa: BLE001 - the lattice numbers still stand
            out["print"] = {"error": str(exc)[:200]}
        # the same verdict `scores` step=fit gives this piece (score_grid also weighs the print: flips, squeeze,
        # mirrored, neck_pull): the lattice alone said ok while scores failed on six samples, and agents stopped
        # on the wrong one. `lattice_ok` keeps the lattice-only answer.
        v = checks.score_grid(out)
        out["lattice_ok"] = out.get("ok")
        out["ok"] = v["ok"]
        out["verdict"] = {"score": v["score"], "ok": v["ok"], "issues": v["issues"],
                          "note": "the same as scores step=fit for this piece"}
        # whether a reference bend is in force (grid_labels mode=bend saves no lattice, so `saved` never shows it):
        # after a grid_reference_skip the agent could not tell if the bend was gone (round 26 F)
        try:
            _f, bd = self._bend_store(template_id)
            cur = bd.get(piece) or {}
            out["bend"] = {"labels": len(cur.get("labels") or []), "keep_trend": bool(cur.get("keep_trend")),
                           "skip": cur.get("skip") or None}
        except Exception:  # noqa: BLE001 - a piece with no bend store
            out["bend"] = None
        return {"piece": piece, "kind": g["kind"], "saved": g["saved"], **out}

    def print_review(self, template_id: str, piece: str | None = None, box=None, design: str | None = None,
                     defects: bool = True, scale: float | None = None, version: str | int | None = "draft",
                     size: int = 1100) -> tuple[bytes, dict]:
        """A close look at what prints: the mockup rendered at the photo's size with `design` (default the template's
        numbered squares, so a square that repeats, turns or breaks shows), cut to `box` [x0, y0, x1, y1] photo px
        (else `piece`'s box, else the garment), zoomed to about `size` px, rulers in photo px. With `defects` each
        piece's print problems are tinted (magenta flip, red tear, blue squeezed, yellow stretched) and grouped into
        numbered spots, worst first: {spots: [{n, piece, box, flip_px, ...}], box, scale}."""
        from fullprint import checks
        from fullprint.pixels import RULER, _font
        from PIL import ImageDraw
        t, _ = self._load(template_id)
        prep = self.prepared(template_id, version)
        pieces = [layer.piece for layer in t.layers if layer.printable]
        kind = t.printKind or printfile.guess_kind(pieces)
        src = design or f"print-template:{kind}/{printfile.NUMBERED}"
        req = {"templateId": template_id, "design": {"mode": "printFile", "image": src}, "version": version}
        data, _ms = self.render(req)
        img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).copy()
        H, W = img.shape[:2]
        spots = []
        if defects:
            pc = self._print_crops(t, prep=prep)
            full = {k: np.zeros((H, W), bool) for k in checks.DEFECT_COLORS}
            owner = np.full((H, W), "", object)
            for lay, lm in zip(prep.layers, prep.maps):
                m = pc["maps"].get(lay.piece)
                if m is None or lm.uv is None or (piece and lay.piece != piece):
                    continue
                d = checks.print_defects(self._dart_shut(pc, lay.piece, m), lm.uv, lm.alpha > 0.5)
                if d is None:
                    continue
                x0, y0, x1, y1 = lm.box
                for k in checks.DEFECT_COLORS:
                    sub = d[k][: y1 - y0, : x1 - x0]
                    full[k][y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]] |= sub
                owner[y0:y1, x0:x1][(lm.alpha > 0.5)[: y1 - y0, : x1 - x0]] = lay.piece
            for k, col in checks.DEFECT_COLORS.items():
                img[full[k]] = (0.35 * img[full[k]] + 0.65 * np.array(col)).astype(np.uint8)
            spots = checks.defect_clusters(full)
            for sp in spots:
                bx0, by0, bx1, by1 = sp["box"]
                names = owner[by0:by1, bx0:bx1]
                names = names[names != ""]
                sp["piece"] = max(set(names.tolist()), key=names.tolist().count) if names.size else None
        # the view's box
        if box is not None:
            x0, y0, x1, y1 = [int(round(v)) for v in box]
        else:
            if piece:
                lm = next((lm for lay, lm in zip(prep.layers, prep.maps) if lay.piece == piece), None)
                if lm is None:
                    raise AopError(f"no piece {piece!r}", 404)
                x0, y0, x1, y1 = lm.box
            else:
                xs = [lm.box for lm in prep.maps if lm.box is not None]
                x0, y0 = min(b[0] for b in xs), min(b[1] for b in xs)
                x1, y1 = max(b[2] for b in xs), max(b[3] for b in xs)
            pad = int(0.04 * max(x1 - x0, y1 - y0)) + 4
            x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            raise AopError("box: outside the photo")
        sc = float(scale or min(24.0, size / max(x1 - x0, y1 - y0)))
        vw, vh = max(1, int((x1 - x0) * sc)), max(1, int((y1 - y0) * sc))
        im = Image.fromarray(img[y0:y1, x0:x1]).resize((vw, vh), Image.NEAREST if sc >= 3 else Image.LANCZOS)
        out = Image.new("RGB", (vw + RULER, vh + RULER), (245, 245, 245))
        out.paste(im, (RULER, RULER))
        dr = ImageDraw.Draw(out)
        f = _font(11)
        step = next(s for s in (5, 10, 20, 25, 50, 100, 200, 250, 500) if s * sc >= 46)
        for x in range(-(-x0 // step) * step, x1 + 1, step):
            X = RULER + int(round((x - x0) * sc))
            dr.line([(X, RULER - 6), (X, RULER)], fill=(0, 0, 0))
            dr.text((X + 2, 4), str(x), fill=(0, 0, 0), font=f)
        for y in range(-(-y0 // step) * step, y1 + 1, step):
            Y = RULER + int(round((y - y0) * sc))
            dr.line([(RULER - 6, Y), (RULER, Y)], fill=(0, 0, 0))
            dr.text((1, Y + 1), str(y), fill=(0, 0, 0), font=f)
        for sp in spots:
            bx0, by0, bx1, by1 = sp["box"]
            if bx1 < x0 or by1 < y0 or bx0 > x1 or by0 > y1:
                continue
            X0, Y0 = RULER + (bx0 - x0) * sc - 3, RULER + (by0 - y0) * sc - 3
            X1, Y1 = RULER + (bx1 - x0) * sc + 3, RULER + (by1 - y0) * sc + 3
            dr.rectangle([X0, Y0, X1, Y1], outline=(230, 0, 0), width=2)
            dr.text((X0 + 2, Y0 - 14), str(sp["n"]), fill=(230, 0, 0), font=_font(13))
        inside = [sp for sp in spots if not (sp["box"][2] < x0 or sp["box"][3] < y0 or sp["box"][0] > x1
                                              or sp["box"][1] > y1)]
        info = {"box": [x0, y0, x1, y1], "scale": round(sc, 3), "design": src, "spots": inside[:40],
                "spots_in_view": len(inside), "spots_total": len(spots),
                "legend": "magenta flip, red tear, blue squeezed (<1/4 area), yellow stretched (>4x); red boxes = spots"}
        buf = io.BytesIO()
        out.save(buf, "PNG")
        return buf.getvalue(), info

    def _print_field(self, template_id: str, piece: str, prep) -> dict:
        """The template point each pixel of the piece prints from (as the render takes it), checked."""
        from fullprint import checks
        t, _ = self._load(template_id)
        pc = self._print_crops(t, prep=prep)
        m = pc["maps"].get(piece)
        lm = next((lm for lay, lm in zip(prep.layers, prep.maps) if lay.piece == piece), None)
        if lm is None or lm.uv is None:
            return {"error": "no layer map"}
        if m is None:  # a box laid whole: an even map
            x, y, w, h = pc["crops"][piece]
            g = np.linspace(0, 1, 48)
            m = np.stack(np.meshgrid(x + g * w, y + g * h), -1)
        return checks.print_field(self._dart_shut(pc, piece, m), lm.uv, lm.alpha > 0.5)

    @staticmethod
    def _dart_shut(pc: dict, piece: str, m) -> np.ndarray:
        """A piece's print map as measured: with a sewn-shut dart (a cap's front) the map is taken with the dart
        closed, as the fabric is sewn - its two sides meet on the seam, so the jump across the notch the render
        skips is no stretch or tear (cap01front crown: 4.8k px "stretched" along the centre seam)."""
        m = np.asarray(m, np.float32)
        dart = (pc.get("darts") or {}).get(piece)
        if not dart:
            return m
        cw = np.asarray(dart["canvas"], np.float64)
        d = {k: np.asarray(dart[k], np.float64) for k in ("apex", "a", "b")}
        shut = printfile.dart_close(m.reshape(-1, 2).astype(np.float64) * cw, d) / cw
        return shut.reshape(m.shape).astype(np.float32)

    def step_score(self, template_id: str, step: str) -> dict:
        """A build step's score 0..100 (checks.PASS passes) and what still fails. white | split | reference | fit
        (fit: each piece, the step's score = its worst piece)."""
        from fullprint import checks, gridref
        t, d = self._load(template_id)
        if step == "white":
            if not (d / "white.png").is_file():
                return {"step": step, "score": None, "ok": False, "issues": ["chưa chạy"]}
            return {"step": step, **checks.score_white(self.white_check(template_id))}
        if step == "split":
            c = self.split_check(template_id)
            gpx = sum((c.get("panels") or {}).values()) or 1
            return {"step": step, **checks.score_split(c, gpx)}
        if step == "reference":
            if not {x.piece for x in t.layers if x.printable} & set(self.REF_PIECES) and t.layers:
                # a cap: no body / sleeve piece, so no numbered-garment picture to make (the agent skips the step)
                return {"step": step, "score": 100, "ok": True, "pass": checks.PASS, "pieces": {},
                        "issues": [], "note": "không có mảnh F/B/L/R: không cần ảnh tham chiếu"}
            if not (d / gridref.REF_FILE).is_file():
                return {"step": step, "score": 0, "ok": False, "pass": checks.PASS, "issues": ["chưa có ảnh lưới"]}
            rep = (self._agent_state(d).get("reference_report") or "").strip()
            notes = self._ref_notes(d)
            issues = [] if notes else ["chưa có ghi chú phân tích ảnh (bước A)"]
            # every fit piece needs a decision on the reference: bent through its labels, or a reason it was left out.
            # Rounds 4-12 drew the picture and then used no label at all, unnoticed ("đều thiếu bước Ảnh lưới tham
            # chiếu"): leaving the step out now fails it
            pieces = self.reference_decisions(template_id)
            for p, v in pieces.items():
                if v["state"] == "missing":
                    issues.append(f"{p}: chưa dùng ảnh tham chiếu (chưa uốn theo nhãn - grid_labels mode=bend - "
                                  f"cũng chưa ghi lý do bỏ - grid_reference_skip)")
            done = sum(v["state"] != "missing" for v in pieces.values())
            score = round(100 * (0.2 * bool(notes) + 0.8 * done / max(1, len(pieces))))
            return {"step": step, "score": score, "ok": not issues, "pass": checks.PASS, "pieces": pieces,
                    "issues": issues, "report": rep[-1500:]}
        if step == "fit":
            pieces = {}
            for layer in t.layers:
                if not layer.printable or layer.mesh is None:
                    continue
                try:
                    c = self.grid_check(template_id, layer.piece)
                except AopError as exc:
                    pieces[layer.piece] = {"score": None, "ok": False, "issues": [str(exc)]}
                    continue
                pieces[layer.piece] = {**checks.score_grid(c), "saved": c.get("saved"),
                                       "seam_px": (c.get("seam_to_edge_px") or {}).get("median"),
                                       "coverage": c.get("coverage"), "folds": c.get("folds")}
            # a piece painted on the panel map but dropped when the template was built has no grid at all, so it
            # never shows up above: da6b54's collar vanished after labels_apply and every piece still "passed"
            lp = d / "labels.png"
            if lp.is_file():
                lab = np.array(Image.open(lp))
                for name in checks.missing_pieces(lab, [layer.piece for layer in t.layers]):
                    pieces[name] = {"score": 0, "ok": False, "missing": True,
                                    "issues": [f"mảnh có trên bản đồ (labels.png) nhưng bị bỏ khi dựng template: "
                                               f"không có lưới in"]}
            scores = [v["score"] for v in pieces.values() if v["score"] is not None]
            return {"step": step, "score": min(scores) if scores else None,
                    "ok": bool(pieces) and all(v["ok"] for v in pieces.values()), "pass": checks.PASS,
                    "pieces": pieces, "issues": [f"{p}: {i}" for p, v in pieces.items() for i in v["issues"]]}
        raise AopError("step: white | split | reference | fit")

    @staticmethod
    def _agent_state(d: Path) -> dict:
        try:
            st = json.loads((d / "agent.json").read_text())
        except (OSError, ValueError):
            return {}
        for item in st.get("steps", []):
            if item.get("reference_report"):
                return {"reference_report": item["reference_report"]}
        return {}

    def grid_view(self, template_id: str, piece: str, box=None) -> tuple[bytes, dict]:
        from fullprint import checks
        g, mask, seam, prep, spec = self._grid_ctx(template_id, piece)
        photo = (np.clip(prep.photo, 0, 1) * 255 + 0.5).astype(np.uint8)
        design = self._grid_design(g["kind"], spec, g["crop"])
        return self._spaced(g.get("us"), g.get("vs"), checks.grid_view, photo, mask, g["points"], g["cols"],
                            g["rows"], seam, design, vis=g["vis"], box=box, dart=g.get("dart"))

    def _grid_history(self, template_id: str, piece: str) -> Path:
        d = self._dir(template_id) / "grid-history"
        d.mkdir(exist_ok=True)
        return d / f"{piece}.json"

    def _grid_save(self, template_id: str, piece: str, cols: int, rows: int, points, note: str,
                   us=None, vs=None) -> None:
        """Save a piece's grid (the one before goes on its undo list), publish (the render uses it at once).
        us / vs: the lattice's column / row fractions when uneven (None = even)."""
        prev = self.print_grid(template_id, piece)
        f = self._grid_history(template_id, piece)
        hist = json.loads(f.read_text()) if f.is_file() else []
        hist.append({k: prev.get(k) for k in ("cols", "rows", "points", "saved", "us", "vs", "tri")})
        f.write_text(json.dumps(hist[-30:]))
        self.set_print_grid(template_id, piece, {"cols": cols, "rows": rows, "us": us, "vs": vs,
                                                 "points": np.asarray(points, float).round(2).tolist()})
        self.publish(template_id, note)

    SNAP_PASSES = (130, 40, 20)  # max_px of the snaps grid_auto tries after the machine's fit, far to near

    def grid_auto(self, template_id: str, piece: str, cols: int | None = None, rows: int | None = None,
                  snap: bool | None = None) -> dict:
        """The machine's fit of one piece (printfile.auto_grid) saved as its grid; then (`snap`) the seam pulled onto
        the piece's edge in a few passes, each kept only if the seam lands closer without folding the grid. Checked."""
        from fullprint import checks
        if snap is None:
            snap = self.settings()["grid"]["auto_snap"]
        # a body's lattice is the machine's own 30 x 38: col_form reads the side cells and the rows from it (a 15 x 19
        # lattice left 7 rows and one cell a side - Kiểm duyệt 2026-12-11c)
        dc, dr = printfile.BAND_GRID if printfile._base(piece) in printfile.BAND_PIECES else \
            ((30, 38) if printfile._base(piece) in ("F", "B") else (15, 19))
        cols, rows = int(cols or dc), int(rows or dr)  # the standard lattice unless asked
        g = self.print_grid(template_id, piece, cols, rows)
        gc, mask, seam, _, _ = self._grid_ctx(template_id, piece)
        dart = gc.get("dart")
        t, _ = self._load(template_id)
        vis = printfile.visible_span(piece, next((x for x in t.layers if x.piece == piece), None), t.layers)
        pts = np.asarray(g["auto"], float)
        front = printfile._base(piece) == "F"
        # a back is a body too (row_even, col_form, neck_pull...): judged as one here, the lattice kept is the one
        # scores will judge (Kiểm duyệt 2026-12-11: B and the snap / cover passes were checked as a plain piece)
        body = printfile._base(piece) in ("F", "B")
        best = checks.grid_check(pts, g["cols"], g["rows"], mask, seam, vis, dart=dart, body=body, front=front)
        alt = None
        if front and printfile.ARMHOLE_BY_ROW:
            # the shoulder laid partly by row too: a gull wing round the collar (shoulder_wing) against the rows under
            # the neck bowed up (neck_pull) - which share suits a photo differs, so each is tried, the best lattice kept
            base, top = printfile.SHOULDER_BY_ROW, checks.score_grid(best)["score"] or 0
            for share in printfile.SHOULDER_ALTS:
                printfile.SHOULDER_BY_ROW = share
                try:
                    q = np.asarray(self.print_grid(template_id, piece, cols, rows)["auto"], float)
                finally:
                    printfile.SHOULDER_BY_ROW = base
                c = checks.grid_check(q, g["cols"], g["rows"], mask, seam, vis, dart=dart, body=True, front=True)
                sc = checks.score_grid(c)["score"] or 0
                if sc > top and c["folds"] <= best["folds"]:
                    pts, best, top, alt = q, c, sc, share
        passes = []
        for m in self.SNAP_PASSES if snap else ():
            new, _ = checks.grid_ops(pts, g["cols"], g["rows"], [{"op": "snap", "max_px": m}], mask, seam, vis,
                                     dart=dart)
            c = checks.grid_check(new, g["cols"], g["rows"], mask, seam, vis, dart=dart, body=body, front=front)
            med, old = c["seam_to_edge_px"]["median"], best["seam_to_edge_px"]["median"]
            kept = med is not None and old is not None and med < old - 0.3 and c["folds"] <= best["folds"] \
                and c["coverage"] >= best["coverage"] - 0.002 and not _flatter(best, c)
            passes.append({"max_px": m, "median_px": med, "kept": bool(kept)})
            if kept:
                pts, best = new, c
        cover = None
        if printfile._base(piece) in printfile.BAND_PIECES and best["uncovered_px"] > 0:
            # a band's tips run on past where the fit ends them (dfe2's collar curling round the nape): nudge the end
            # columns' nodes over the bare px, kept only if nothing folds more
            ends = [{"op": "cover", "cols": [0, 5]}, {"op": "cover", "cols": [g["cols"] - 5, g["cols"]]}]
            new, rep = checks.grid_ops(pts, g["cols"], g["rows"], ends, mask, seam, vis, dart=dart)
            c = checks.grid_check(new, g["cols"], g["rows"], mask, seam, vis, dart=dart, body=body, front=front)
            if c["folds"] <= best["folds"] and c["uncovered_px"] < best["uncovered_px"] and not _flatter(best, c):
                pts, best, cover = new, c, rep
        before = checks.score_grid(self.grid_check(template_id, piece))["score"]  # what renders now
        self._grid_save(template_id, piece, cols, rows, pts, f"ghép tự động {piece}")
        after = self.grid_check(template_id, piece)
        if before is not None and checks.score_grid(after)["score"] < before:
            # never worse than what was there: a 48 x 4 collar lattice that suited dfe2 left b9b8's collar 91 -> 87
            # against the unsaved machine fit
            self.grid_undo(template_id, piece)
            return {"snap_passes": passes, "cover": cover, "kept_previous": True, "shoulder_by_row": alt,
                    "tried_score": checks.score_grid(after)["score"], **self.grid_check(template_id, piece)}
        return {"snap_passes": passes, "cover": cover, "shoulder_by_row": alt, **after}

    def grid_edit(self, template_id: str, piece: str, ops: list) -> dict:
        """Edit one piece's grid (checks.grid_ops: move / affine / snap / smooth on blocks of nodes), save, check."""
        from fullprint import checks
        if not isinstance(ops, list) or not ops:
            raise AopError("ops: a non-empty list")
        g, mask, seam, _, _ = self._grid_ctx(template_id, piece)
        try:
            pts, report = self._spaced(g.get("us"), g.get("vs"), checks.grid_ops, g["points"], g["cols"], g["rows"],
                                       ops, mask, seam, g["vis"], dart=g.get("dart"), refine=True)
        except ValueError as exc:
            raise AopError(str(exc)) from None
        cols, rows = next((r["lattice"] for r in reversed(report) if r.get("lattice")), (g["cols"], g["rows"]))
        us, vs = (_split_fracs(g.get(k), n, m) for k, n, m in (("us", g["cols"], cols), ("vs", g["rows"], rows)))
        self._grid_save(template_id, piece, cols, rows, pts, f"chỉnh lưới {piece}", us, vs)
        return {"ops": report, **self.grid_check(template_id, piece)}

    def grid_undo(self, template_id: str, piece: str) -> dict:
        f = self._grid_history(template_id, piece)
        hist = json.loads(f.read_text()) if f.is_file() else []
        if not hist:
            # no saved lattice to step back to: the last bend (grid_labels mode=bend) is the step - back to the labels
            # before it (none: the plain machine fit). Before, a bend could not be taken back through the tools.
            bf, data = self._bend_store(template_id)
            cur = data.get(piece) or {}
            bh = cur.get("history") or []
            if not cur.get("labels") and not bh:
                raise AopError("nothing to undo", 409)
            cur["labels"] = bh.pop() if bh else []
            cur["history"] = bh
            data[piece] = cur
            bf.write_text(json.dumps(data, ensure_ascii=False))
            self.publish(template_id, f"hoàn tác uốn {piece}")
            return self.grid_check(template_id, piece)
        last = hist.pop()
        f.write_text(json.dumps(hist))
        self.set_print_grid(template_id, piece, last if last.get("saved") else {"reset": True})
        self.publish(template_id, f"hoàn tác lưới {piece}")
        return self.grid_check(template_id, piece)

    # --- step 3 from a reference picture (fullprint/gridref.py) ---------------------------------------------------------
    def _ref_notes(self, d: Path, notes: str | None = None) -> str:
        """The photo notes added to the reference prompt (gridref.NOTES_FILE); `notes` given: saved first."""
        from fullprint import gridref
        f = d / gridref.NOTES_FILE
        if notes is not None:
            self._ref_save(d, notes=notes.strip())
        return self._ref_read(d).get("notes") or ""

    def _ref_read(self, d: Path) -> dict:
        from fullprint import gridref
        try:
            return json.loads((d / gridref.NOTES_FILE).read_text())
        except (OSError, ValueError):
            return {}

    def _ref_save(self, d: Path, **kw) -> None:
        from fullprint import gridref
        cur = {**self._ref_read(d), **kw, "saved": time.time()}
        (d / gridref.NOTES_FILE).write_text(json.dumps(cur, ensure_ascii=False))

    def _ref_view(self, d: Path, view: str | None = None) -> str | None:
        """The photo's view for the reference prompt: front | back | side (gridref.VIEW_TEXT), kept with the notes;
        None: told by the pieces (B without F = back)."""
        from fullprint import gridref
        if view is not None:
            if view not in gridref.VIEW_TEXT and view != "auto":
                raise AopError("view: front | back | side | auto")
            self._ref_save(d, view=None if view == "auto" else view)
        return self._ref_read(d).get("view")

    @staticmethod
    def _sleeve_spans(t) -> dict:
        """Each sleeve's visible part across its flat piece (its sleeve_view turn, else the view's default)."""
        return {x.piece: printfile.visible_span(x.piece, x, t.layers) for x in t.layers if x.piece in ("L", "R")}

    @staticmethod
    def _hem_in_frame(d: Path) -> bool:
        """Whether the photo shows the body's hem (gridref.hem_in_frame on labels.png); True without a panel map."""
        from fullprint import gridref
        f = d / "labels.png"
        if not f.is_file():
            return True
        return gridref.hem_in_frame(np.asarray(Image.open(f).convert("L"), np.int32))

    def ref_lessons(self, add: str | None = None, remove: int | None = None) -> list[str]:
        """The reference prompt's lessons: the enabled "reference" rows of the prompt-rules page (prompt_rules.py,
        every template's prompt). `add` a new one, `remove` one by its index in this list (turns the row off)."""
        if add and add.strip():
            prompt_rules.add(self.root, "reference", add, source="agent")
        if remove is not None:
            rows = [r for r in prompt_rules.load(self.root) if r.get("part") == "reference" and r.get("on", True)]
            if 0 <= remove < len(rows):
                prompt_rules.update(self.root, rows[remove]["id"], {"on": False})
        return prompt_rules.texts(self.root, "reference")

    # --- the prompt-rules page (#/rules) --------------------------------------------------------------------------------
    def prompt_rules(self) -> dict:
        """Every part's rows and the prompt it ends up in (base + enabled rows)."""
        from fullprint import seamlines
        from fullprint.layers import PAINT_PROMPT
        from fullprint.steps.normalize import NORMALIZE_PROMPT
        base = {"white": NORMALIZE_PROMPT, "split": PAINT_PROMPT, "seamlines": seamlines.PROMPT,
                "reference": "(prompt chung + layout facts của template + ghi chú từng ảnh: xem ở trang bước 1 của mẫu)"}
        return {"parts": [{"key": k, "name": n, "where": w, "base": base.get(k, ""),
                           "prompt": base.get(k, "") + prompt_rules.suffix(self.root, k)}
                          for k, (n, w) in prompt_rules.PARTS.items()],
                "rows": prompt_rules.load(self.root)}

    # --- what the agents found missing (feedback.py): tools, checks, harness steps, rules -----------------------------
    def feedback_list(self, status: str | None = "open", kind: str | None = None, brief: bool = False) -> dict:
        from fullprint import feedback
        return feedback.listing(self.root, status or None, kind or None, brief=brief)

    def feedback_add(self, body: dict) -> dict:
        from fullprint import feedback
        try:
            return feedback.add(self.root, str(body.get("kind", "")), str(body.get("text", "")),
                                str(body.get("template", "") or ""), str(body.get("piece", "") or ""),
                                body.get("where"), str(body.get("evidence", "") or ""),
                                str(body.get("source", "") or "page"))
        except feedback.FeedbackError as exc:
            raise AopError(str(exc)) from None

    def feedback_update(self, rid: str, body: dict) -> dict:
        from fullprint import feedback
        try:
            return feedback.update(self.root, rid, body.get("status"), body.get("resolution"))
        except feedback.FeedbackError as exc:
            raise AopError(str(exc), 404 if "no feedback" in str(exc) else 400) from None

    def prompt_rule_add(self, body: dict) -> dict:
        try:
            return prompt_rules.add(self.root, str(body.get("part", "")), str(body.get("text", "")),
                                    str(body.get("note", "")), str(body.get("source", "") or "page"))
        except prompt_rules.RuleError as exc:
            raise AopError(str(exc)) from None

    def prompt_rule_update(self, rid: str, body: dict) -> dict:
        try:
            return prompt_rules.update(self.root, rid, body)
        except prompt_rules.RuleError as exc:
            raise AopError(str(exc), 404 if "no rule" in str(exc) else 422) from None

    def prompt_rule_remove(self, rid: str) -> dict:
        try:
            return prompt_rules.remove(self.root, rid)
        except prompt_rules.RuleError as exc:
            raise AopError(str(exc), 404) from None

    def _machine_print(self, template_id: str, version="draft") -> Image.Image:
        """The mockup with the template's numbered squares as the machine lays them now (photo-sized RGB)."""
        t, _ = self._load(template_id)
        pieces = [x.piece for x in t.layers if x.printable]
        kind = t.printKind or printfile.guess_kind(pieces)
        req = {"templateId": template_id, "version": version,
               "design": {"mode": "printFile", "image": f"print-template:{kind}/{printfile.NUMBERED}"}}
        data, _ms = self.render(req)
        return Image.open(io.BytesIO(data)).convert("RGB")

    def grid_reference_diff(self, template_id: str, step: int = 24) -> tuple[bytes, dict]:
        """How far the reference picture (grid_ref.png) moved the print from the machine's (dense optical flow, px
        per piece): small = the picture keeps the measured geometry and only adds folds / light; large = it drew its
        own layout. Compared with grid_ref_base.png (what refine mode was given), else the machine's print now.
        (png: the reference tinted green -> red by how far, arrows; info {pieces: {median_px, p90_px, ...}})."""
        from fullprint import gridref
        t, d = self._load(template_id)
        f = d / gridref.REF_FILE
        if not f.is_file():
            raise AopError("no reference picture yet (grid_reference)", 404)
        ref = Image.open(f).convert("RGB")
        bf = d / gridref.REF_BASE
        base = Image.open(bf).convert("RGB") if bf.is_file() else self._machine_print(template_id)
        base = base.resize(ref.size, Image.LANCZOS)
        masks = self._piece_masks(self.prepared(template_id))
        R, B = np.asarray(ref), np.asarray(base)
        masks = {k: (m if m.shape == R.shape[:2] else
                     cv2.resize(m.astype(np.uint8), ref.size, interpolation=cv2.INTER_NEAREST).astype(bool))
                 for k, m in masks.items() if m is not None}
        flow, stats = gridref.flow_diff(B, R, masks)
        garment = np.logical_or.reduce(list(masks.values())) if masks else np.ones(R.shape[:2], bool)
        img = Image.fromarray(gridref.flow_view(R, flow, garment, step))
        img.thumbnail((1400, 1400))
        buf = io.BytesIO()
        img.save(buf, "PNG")
        mags = [v["median_px"] for v in stats.values()]
        return buf.getvalue(), {"base": "grid_ref_base.png" if bf.is_file() else "machine print now",
                                "pieces": stats, "median_px": round(float(np.median(mags)), 1) if mags else None}

    def grid_from_reference(self, template_id: str, piece: str, edge_px: float = 12.0, max_px: float = 20.0) -> dict:
        """Bend the piece's grid by the folds the reference picture drew: each lattice node moves by the optical flow
        (machine print -> grid_ref.png) at its photo point, capped at `max_px` (a larger move is the model's own
        layout, not a fold), faded to 0 within `edge_px` of the piece's edge (the seams stay where they were measured).
        For a refine-mode picture (grid_reference mode=refine). Saved like grid_edit (grid_undo goes back)."""
        from fullprint import gridref
        t, d = self._load(template_id)
        f = d / gridref.REF_FILE
        if not f.is_file():
            raise AopError("no reference picture yet (grid_reference mode=refine)", 404)
        g, mask, seam, prep, _ = self._grid_ctx(template_id, piece)
        if not g["saved"] and piece in printfile.HARMONIC:
            # unsaved, it renders by the harmonic fit through its mesh (finer than any lattice): saving a lattice
            # here made it worse (b9b8 R 98 -> 0)
            raise AopError(f"{piece} renders by the harmonic fit (no saved grid): left as it is", 409)
        ref = np.asarray(Image.open(f).convert("RGB").resize(mask.shape[::-1], Image.LANCZOS))
        bf = d / gridref.REF_BASE
        base = Image.open(bf).convert("RGB") if bf.is_file() else self._machine_print(template_id)
        base = np.asarray(base.resize(mask.shape[::-1], Image.LANCZOS))
        flow, stats = gridref.flow_diff(base, ref, {piece: mask})
        P = np.asarray(g["points"], np.float64)
        h, w = mask.shape
        xi = np.clip(np.round(P[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(P[:, 1]).astype(int), 0, h - 1)
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        fade = np.clip(dist[yi, xi] / max(edge_px, 1e-6), 0, 1)
        mv = flow[yi, xi].astype(np.float64)
        n = np.hypot(mv[:, 0], mv[:, 1])
        mv *= (np.minimum(n, max_px) / np.maximum(n, 1e-9))[:, None]
        new = P + mv * fade[:, None]
        before = checks_mod().score_grid(self.grid_check(template_id, piece))["score"]
        self._grid_save(template_id, piece, g["cols"], g["rows"], new, f"lưới {piece} theo nếp ảnh tham chiếu",
                        g.get("us"), g.get("vs"))
        out = self.grid_check(template_id, piece)
        return {"flow": stats.get(piece), "moved_median_px": round(float(np.median(np.hypot(*(mv * fade[:, None]).T))), 1),
                "score_before": before, "score": checks_mod().score_grid(out)["score"], **out}

    def grid_reference_job(self, template_id: str, provider: str | None = None, notes: str | None = None,
                           mode: str = "dress", fresh: bool = False, view: str | None = None) -> dict:
        """The image model (Codex, 0đ; it only draws) dresses step 1's white garment in the print template's numbered
        squares (cut pieces only): grid_ref.png, photo-sized. `notes`: what was read on this photo (pose, outer
        lines, what to avoid), added to the prompt and kept for the next run (None: the kept ones). A job; then
        grid_reference_view / grid_labels per piece. fresh: draw anew (not the cached picture of the same ask)."""
        from fullprint import gridref
        from fullprint.ai import codex
        t, d = self._load(template_id)
        if not (d / "white.png").is_file():
            raise AopError("step 1 first: no white.png (step_white)", 409)
        provider = provider or self.settings()["image"]["provider"]
        client = self._ai_client(provider)
        if not hasattr(client, "edit_images"):
            raise AopError(f"provider {provider} cannot take two pictures (use codex)")
        pieces = [x.piece for x in t.layers if x.printable]
        kind = t.printKind or printfile.guess_kind(pieces)
        spec = self.print_template(kind)
        if mode not in ("dress", "refine"):
            raise AopError("mode: dress | refine")
        if mode == "refine":
            # the dress mode's notes / lessons (red lines, how to wrap a sleeve) do not apply: only notes given now
            text = gridref.refine_prompt(spec, notes or "")
        else:
            text = gridref.prompt(spec, pieces, self._ref_notes(d, notes), self.ref_lessons(), self._ref_view(d, view),
                                  self._hem_in_frame(d), self._sleeve_spans(t))

        def fn(job_id):
            white = Image.open(d / "white.png").convert("RGB")
            if mode == "refine":  # the machine's print (correct seams): the model only makes it look real
                second = self._machine_print(template_id)
                second.save(d / gridref.REF_BASE)
            else:
                num = Image.open(printfile.numbered_design(self.root / "print-templates" / kind, spec))
                second = gridref.cut_template(spec, num, pieces)
                second.save(d / gridref.REF_TEMPLATE)
                (d / gridref.REF_BASE).unlink(missing_ok=True)
            t0 = time.perf_counter()
            with codex.fresh(fresh):
                out = client.edit_images([white, second], text)
            photo = self.read_image(t.image, d)
            out.convert("RGB").resize(photo.size, Image.LANCZOS).save(d / gridref.REF_FILE)
            return {"file": gridref.REF_FILE, "kind": kind, "mode": mode, "s": round(time.perf_counter() - t0, 1),
                    "cost_usd": sum((r.get("cost_usd") or 0) for r in client.usage)}
        return self.submit("reference", fn)

    def grid_reference_input(self, template_id: str) -> dict:
        """What the reference job sends the image model: {prompt, template (the cut pieces' file, made now if
        missing), white, reference (whether grid_ref.png exists)}."""
        from fullprint import gridref
        t, d = self._load(template_id)
        pieces = [x.piece for x in t.layers if x.printable]
        kind = t.printKind or printfile.guess_kind(pieces)
        spec = self.print_template(kind)
        f = d / gridref.REF_TEMPLATE
        if not f.is_file() and pieces:
            num = Image.open(printfile.numbered_design(self.root / "print-templates" / kind, spec))
            gridref.cut_template(spec, num, pieces).save(f)
        notes, view, hem, spans = self._ref_notes(d), self._ref_view(d), self._hem_in_frame(d), self._sleeve_spans(t)
        return {"kind": kind, "prompt": gridref.prompt(spec, pieces, notes, self.ref_lessons(), view, hem, spans),
                "notes": notes, "lessons": self.ref_lessons(), "view": view or gridref.photo_view(pieces),
                "layout_facts": gridref.facts(spec, pieces, view, hem, spans), "hem_in_frame": hem,
                "base_prompt": gridref.base_prompt(spec, pieces, view), "template": f.is_file(),
                "white": (d / "white.png").is_file(), "reference": (d / gridref.REF_FILE).is_file()}

    def grid_reference_brief(self, template_id: str) -> tuple[bytes, bytes, dict]:
        """Step A of the reference (the agent reads the photo before the image model draws): (white photo PNG with a
        ruler-free 1024 px view, the cut template PNG, grid_reference_input's info + the photo's pieces)."""
        info = self.grid_reference_input(template_id)
        t, d = self._load(template_id)
        from fullprint import gridref
        out = []
        for name in ("white.png", gridref.REF_TEMPLATE):
            if not (d / name).is_file():
                raise AopError(f"no {name} yet (step 1 first)", 409)
            im = Image.open(d / name).convert("RGB")
            im.thumbnail((1024, 1024))
            buf = io.BytesIO()
            im.save(buf, "PNG")
            out.append(buf.getvalue())
        info["pieces"] = [x.piece for x in t.layers if x.printable]
        info["photo_size"] = list(self.read_image(t.image, d).size)
        if (d / "labels.png").is_file():  # measured anchors for the notes: never place them by eye
            from fullprint import pixels
            info["photo_anchors"] = gridref.photo_anchors(pixels.load_labels(d, tuple(info["photo_size"])))
        return out[0], out[1], info

    def _numbered_mock(self, template_id: str, kind: str, size) -> np.ndarray:
        data, _ = self.render({"templateId": template_id, "maxSize": max(size),
                               "design": {"mode": "printFile", "image": f"print-template:{kind}/{printfile.NUMBERED}"}})
        im = Image.open(io.BytesIO(data)).convert("RGB")
        return np.asarray(im if im.size == tuple(size) else im.resize(size, Image.LANCZOS))

    def grid_reference_view(self, template_id: str, piece: str, box=None, scale: float | None = None):
        """(PNG [reference | now], info): the reference picture and the current mockup of the numbered squares over
        a photo box (default: the piece's), rulers in photo px; info lists the piece's labels with where the grid
        puts them now (`now`), the ones on the piece's visible part first."""
        from fullprint import gridref
        t, d = self._load(template_id)
        f = d / gridref.REF_FILE
        if not f.is_file():
            raise AopError("no reference picture yet (grid_reference)", 404)
        g, mask, _, _, spec = self._grid_ctx(template_id, piece)
        ref = np.asarray(Image.open(f).convert("RGB"))
        size = (ref.shape[1], ref.shape[0])
        mock = self._numbered_mock(template_id, g["kind"], size)
        h, w = ref.shape[:2]
        if box is None:
            ys, xs = np.nonzero(mask)
            m = 24
            box = [max(0, xs.min() - m), max(0, ys.min() - m), min(w, xs.max() + m + 1), min(h, ys.max() + m + 1)]
        x0, y0, x1, y1 = [int(v) for v in box]
        scale = float(scale or min(2.0, 760 / max(1, x1 - x0), 1100 / max(1, y1 - y0)))
        labs = gridref.piece_labels(spec, piece, g["crop"])
        now = gridref.lattice_eval(g["points"], g["cols"], g["rows"], np.array([[s, t_] for _, s, t_ in labs])) \
            if labs else np.zeros((0, 2))
        near = cv2.dilate(mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        items = []
        for (name, _, _), (x, y) in zip(labs, now):
            vis = 0 <= int(y) < h and 0 <= int(x) < w and bool(near[int(y), int(x)])
            items.append({"label": name, "now": [round(float(x)), round(float(y))], "on_piece": vis})
        items.sort(key=lambda it: not it["on_piece"])
        png = gridref.view(ref, mock, (x0, y0, x1, y1), [(it["label"], *it["now"]) for it in items if it["on_piece"]],
                           scale)
        buf = io.BytesIO()
        png.save(buf, "PNG")
        info = {"piece": piece, "box": [x0, y0, x1, y1], "scale": round(scale, 3),
                "image_px_to_photo": f"each panel: photo_x = {x0} + (panel_x - 30) / {round(scale, 3)}; "
                                     f"photo_y = {y0} + (panel_y - 30) / {round(scale, 3)}",
                "labels": items}
        return buf.getvalue(), info

    CAP_POSE_FILE = "cap_pose.json"  # {kind, pose: {yaw, pitch, roll, scale, tx, ty, a, c, tilt, bend, persp}, history}

    def _cap_store(self, template_id: str) -> tuple[Path, dict]:
        _, d = self._load(template_id)
        f = d / self.CAP_POSE_FILE
        try:
            return f, json.loads(f.read_text())
        except (OSError, ValueError):
            return f, {}

    def _cap_piece(self, t, spec: dict, piece: str):
        """(template part, pose) when this piece prints through the posed cap model (capmodel), else None: a crown /
        brim of a template whose spec has the part and that has a pose (cap_pose fit / set). Not fitted on its own
        yet: with the model the fit step's checks still fail at the crown's top (seen edge-on by the button) and its
        bottom row, where the mesh fit passes."""
        part = printfile.FIT_PART.get(piece, printfile._base(piece))
        if not CAP_MODEL or not t.id or printfile._base(piece) not in capmodel.PIECES or part not in spec["pieces"]:
            return None
        kind = spec.get("kind") or t.printKind
        _, data = self._cap_store(t.id)
        if data.get("pose") and data.get("kind") in (None, kind):
            return part, capmodel.clean(data["pose"])
        return None

    def cap_pose(self, template_id: str) -> dict:
        """The cap model's pose (None: not fitted yet), the parameters' meaning and bounds."""
        _, data = self._cap_store(template_id)
        return {"pose": data.get("pose"), "fitted": data.get("fitted"), "cost": data.get("cost"),
                "params": capmodel.HELP, "bounds": capmodel.BOUNDS, "undo": len(data.get("history") or [])}

    def _cap_save(self, template_id: str, pose: dict, note: str, **extra) -> dict:
        t, _ = self._load(template_id)
        f, data = self._cap_store(template_id)
        hist = (data.get("history") or [])[-30:]
        if data.get("pose"):
            hist.append(data["pose"])
        kind = t.printKind or printfile.guess_kind([x.piece for x in t.layers if x.printable])
        data = {"kind": kind, "pose": capmodel.clean(pose), "history": hist, **extra}
        f.write_text(json.dumps(data))
        for layer in t.layers:  # a saved step-3 grid wins in the render: the pose would not show
            if printfile._base(layer.piece) in capmodel.PIECES and layer.printGrid is not None:
                self.grid_reset(template_id, layer.piece)
        self.publish(template_id, note)
        return self.cap_pose(template_id)

    def cap_pose_fit(self, template_id: str, keep: list | None = None) -> dict:
        """Fit the cap model to the panel map (labels.png crown / brim masks); `keep`: parameters held at their
        current values (the rest fitted from them)."""
        t, _ = self._load(template_id)
        kind = t.printKind or printfile.guess_kind([x.piece for x in t.layers if x.printable])
        spec = self.print_template(kind)
        labels = self.geo_labels(template_id)
        _, data = self._cap_store(template_id)
        start = None
        if keep and data.get("pose"):
            start = dict(capmodel.clean(data["pose"]), _fixed={k: True for k in keep if k in capmodel.PARAMS})
        p = capmodel.fit(spec, labels, start)
        cost = float(p.pop("cost", 0.0))
        p = capmodel.refine(spec, p, labels)  # the outlines onto the photo pieces' edges
        cost = round(float(p.pop("edge_cost", 0.0)), 2)
        p.pop("edge_cost0", None)
        return self._cap_save(template_id, p, "cap pose fit", fitted=time.strftime("%Y-%m-%d %H:%M"), cost=cost)

    def cap_pose_set(self, template_id: str, values: dict | None = None, add: dict | None = None,
                     undo: bool = False) -> dict:
        """Set parameters (`values`: absolute) or nudge them (`add`: e.g. {"yaw": 5} turns it 5 degrees more), or
        undo the last change."""
        f, data = self._cap_store(template_id)
        if undo:
            hist = data.get("history") or []
            if not hist:
                raise AopError("nothing to undo")
            data["pose"] = hist.pop()
            data["history"] = hist
            f.write_text(json.dumps(data))
            self.publish(template_id, "cap pose undo")
            return self.cap_pose(template_id)
        bad = [k for k in list(values or {}) + list(add or {}) if k not in capmodel.PARAMS]
        if bad:
            raise AopError(f"unknown parameter(s) {bad}: {', '.join(capmodel.PARAMS)}")
        if not data.get("pose"):
            self.cap_pose_fit(template_id)
            f, data = self._cap_store(template_id)
        pose = dict(data["pose"])
        pose.update({k: float(v) for k, v in (values or {}).items()})
        for k, v in (add or {}).items():
            pose[k] = float(pose[k]) + float(v)
        return self._cap_save(template_id, pose, "cap pose set", fitted=data.get("fitted"), cost=data.get("cost"))

    BEND_FILE = "print_bend.json"  # {piece: {kind, labels: [{label, x, y}], history: [...]}}: Claude's reading

    def _bend_store(self, template_id: str) -> tuple[Path, dict]:
        _, d = self._load(template_id)
        f = d / self.BEND_FILE
        try:
            return f, json.loads(f.read_text())
        except (OSError, ValueError):
            return f, {}

    def _bend_points(self, t, kind: str, spec: dict, piece: str):
        """The labels Claude read on the reference for this piece, as [(template canvas px, photo px)] (None: none)."""
        from fullprint import gridref
        if not t.id or piece not in printfile.HARMONIC:
            return None
        try:
            d = self.root / "templates" / t.id
            data = json.loads((d / self.BEND_FILE).read_text()).get(piece) or {}
        except (OSError, ValueError):
            return None
        if data.get("kind") != kind or not data.get("labels"):
            return None
        out = []
        for lb in data["labels"]:
            p = gridref.label_point(spec, str(lb.get("label", "")), piece)
            if p is not None:
                out.append([[float(p[0]), float(p[1])], [float(lb["x"]), float(lb["y"])]])
        if out and data.get("keep_trend"):
            return {"points": out, "keep_trend": True}
        return out or None

    REF_PIECES = ("F", "B", "L", "R")  # the pieces whose grid must be decided against the reference picture

    def reference_decisions(self, template_id: str) -> dict:
        """{piece: {state: bend | skip | missing, labels, reason}} of the template's F / B / L / R: bent through the
        reference's labels, left out with a reason (grid_reference_skip), or not decided yet."""
        t, _ = self._load(template_id)
        pieces = [x.piece for x in t.layers if x.printable]
        kind = t.printKind or printfile.guess_kind(pieces)
        _, data = self._bend_store(template_id)
        out = {}
        for p in pieces:
            if p not in self.REF_PIECES:
                continue
            cur = data.get(p) or {}
            if cur.get("kind") not in (None, kind):
                cur = {}
            if cur.get("labels"):
                out[p] = {"state": "bend", "labels": len(cur["labels"])}
            elif cur.get("skip"):
                out[p] = {"state": "skip", "reason": cur["skip"]}
            else:
                out[p] = {"state": "missing"}
        return out

    def grid_reference_skip(self, template_id: str, piece: str, reason: str) -> dict:
        """Record why the reference's labels are not used on this piece (Codex drew its squares wrong, the bend made
        the print worse, ...): the reference step's decision for it. Drops a bend kept for it."""
        reason = (reason or "").strip()
        if piece not in self.REF_PIECES:
            raise AopError(f"piece: {', '.join(self.REF_PIECES)}")
        if len(reason) < 10:
            raise AopError("reason: say why the reference is not used (what Codex drew wrong / what got worse)")
        t, _ = self._load(template_id)
        kind = t.printKind or printfile.guess_kind([x.piece for x in t.layers if x.printable])
        f, data = self._bend_store(template_id)
        cur = data.get(piece) or {}
        hist = (cur.get("history") or [])[-20:]
        if cur.get("labels"):
            hist.append(cur["labels"])
        data[piece] = {"kind": kind, "labels": [], "skip": reason, "history": hist}
        f.write_text(json.dumps(data, ensure_ascii=False))
        if cur.get("labels"):
            self.publish(template_id, f"bỏ uốn {piece} theo ảnh tham chiếu")
        return {"piece": piece, "state": "skip", "reason": reason}

    def grid_bend(self, template_id: str, piece: str, labels: list | None, reset: bool = False,
                  keep_trend: bool = False) -> dict:
        """Bend the piece's machine fit through the labels read on the reference ([{label, x, y}] photo px of each
        square's centre there): kept beside the fit (not a lattice: a saved lattice folded at a covered edge), the
        moves fade to none at the piece's edge so the seams stay. keep_trend: take the reference's overall shift /
        squeeze too (its rows sit right where the machine's are off: a hoodie front whose machine fit pins the neck
        on the hood's edge). reset: drop them. Then publish and check."""
        if piece not in printfile.HARMONIC:
            raise AopError(f"bend: only {', '.join(printfile.HARMONIC)} (the others: grid_labels)")
        t, _ = self._load(template_id)
        pieces = [x.piece for x in t.layers if x.printable]
        kind = t.printKind or printfile.guess_kind(pieces)
        from fullprint import checks
        # a saved lattice wins in the render: it goes first, so the bent fit shows. Before, grid_reset ran AFTER the
        # new labels were written and dropped them too (round 31: F's bends wiped the saved grid and bent nothing).
        g = self.print_grid(template_id, piece)
        saved = bool(g.get("saved")) and not reset
        before = checks.score_grid(self.grid_check(template_id, piece))["score"] if saved else None
        if saved:
            gf = self._grid_history(template_id, piece)
            gh = json.loads(gf.read_text()) if gf.is_file() else []
            gh.append({k: g[k] for k in ("cols", "rows", "points", "saved")})
            gf.write_text(json.dumps(gh[-30:]))
            self.set_print_grid(template_id, piece, {"reset": True})
        f, data = self._bend_store(template_id)
        cur = data.get(piece) or {}
        prev_entry = json.loads(json.dumps(cur))
        hist = (cur.get("history") or [])[-20:]
        if cur.get("labels"):
            hist.append(cur["labels"])
        if reset:
            data[piece] = {"kind": kind, "labels": [], "history": hist}
        else:
            good = [{"label": str(lb["label"]).upper(), "x": float(lb["x"]), "y": float(lb["y"])} for lb in labels or []
                    if lb.get("label") and lb.get("x") is not None and lb.get("y") is not None]
            if len(good) < 3:
                raise AopError("give at least 3 labels [{label, x, y}]")
            data[piece] = {"kind": kind, "labels": good, "history": hist}
            if keep_trend:
                data[piece]["keep_trend"] = True
        f.write_text(json.dumps(data, ensure_ascii=False))
        self.publish(template_id, f"uốn {piece} theo nhãn ảnh tham chiếu")
        if saved:
            after = checks.score_grid(self.grid_check(template_id, piece))["score"]
            if before is not None and after is not None and after < before:
                # never worse than the saved lattice it replaced (as grid_auto): put the lattice and the labels back,
                # so the agent does not redo grid_auto and its edits (round 31 F: 19 turns)
                if prev_entry:
                    data[piece] = prev_entry
                else:
                    data.pop(piece, None)
                f.write_text(json.dumps(data, ensure_ascii=False))
                self.grid_undo(template_id, piece)
                return {"kept_previous": True, "tried_score": after, "score_kept": before,
                        **self.grid_check(template_id, piece)}
        # which labels the bend could place (the agents asked: "no used / dropped list came back")
        spec = self.print_template(kind)
        from fullprint import gridref
        placed = [lb["label"] for lb in data[piece]["labels"]
                  if gridref.label_point(spec, lb["label"], piece) is not None]
        unknown = [lb["label"] for lb in data[piece]["labels"] if lb["label"] not in placed]
        return {"labels": len(data[piece]["labels"]), "used": placed, "unknown": unknown,
                "keep_trend": bool(data[piece].get("keep_trend")), **self.grid_check(template_id, piece)}

    def grid_labels(self, template_id: str, piece: str, labels: list, dense: bool = True, local: bool = True,
                    mode: str | None = None, keep_trend: bool = False) -> dict:
        """The piece's grid bent through the labels read on the reference ([{label, x, y}] photo px of each square's
        centre there); saved (undo with grid_undo) and checked. dense: a 48 x 48 lattice (bands 48 x 6). local: only the
        bending is taken (the overall shift / squeeze left out, the seams keep the grid's place); False: all of it.
        mode overrides local: "local" | "pinned" (all of the move inside, none at the piece's edge: the reference's
        look with the measured seams) | "free" (all of it, edges too)."""
        from fullprint import gridref
        if mode == "bend":
            return self.grid_bend(template_id, piece, labels, keep_trend=keep_trend)
        if mode:
            if mode not in ("local", "pinned", "free"):
                raise AopError("mode: local | pinned | free | bend")
            local = mode == "local"
        pin = mode == "pinned"
        g, mask, _, _, spec = self._grid_ctx(template_id, piece)
        band = printfile._base(piece) in printfile.BAND_PIECES
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)

        def edge_dist(pts):  # px inside the piece's edge, 0 outside
            p = np.asarray(pts)
            xi = np.clip(np.round(p[:, 0]).astype(int), 0, mask.shape[1] - 1)
            yi = np.clip(np.round(p[:, 1]).astype(int), 0, mask.shape[0] - 1)
            return dist[yi, xi]
        size = ((48, 6) if band else (48, 48)) if dense else None
        try:
            r = gridref.fit(g["points"], g["cols"], g["rows"], g["crop"], spec, piece, labels or [], size, local=local,
                            vis=g["vis"], pin_edges=pin, edge_dist=edge_dist if pin else None)
        except ValueError as exc:
            raise AopError(str(exc)) from None
        self._grid_save(template_id, piece, r["cols"], r["rows"], r["points"],
                        f"lưới {piece} theo ảnh tham chiếu ({len(r['used'])} nhãn)")
        return {"used": r["used"], "dropped": r["dropped"], "unknown": r["unknown"],
                "trend_left_out_px": r.get("trend_left_out_px"),
                **self.grid_check(template_id, piece)}

    # --- the pixel label map (step 2 by hand) ---------------------------------------------------------------------------
    def geo_labels(self, template_id: str) -> np.ndarray:
        """The label map as the pieces' shapes see it (pixels.bridge_labels): gaps a thin thing in front cuts into a
        piece belong to it. For the fits; the print's masks keep the gaps."""
        from fullprint.pixels import bridge_labels
        return bridge_labels(self.labels(template_id))

    def labels(self, template_id: str) -> np.ndarray:
        """(h, w) int label map of the photo: 0 not garment, 1 + index in layers.NAMES. From labels.png (an
        automatic build or an earlier hand edit), else drawn from the pieces' masks."""
        from fullprint.layers import NAMES
        t, d = self._load(template_id)
        photo = self.read_image(t.image, d)
        w, h = photo.size
        f = d / "labels.png"
        if f.is_file():
            lab = np.asarray(Image.open(f).convert("L"), np.int32)
            if lab.shape == (h, w):
                return lab
        lab = np.zeros((h, w), np.int32)
        read = lambda name: self.read_image(name, d)  # noqa: E731
        for layer in t.ordered():
            kind = layer.kind()
            if kind not in NAMES or layer.mask is None:
                continue
            m = draw._mask_of(layer.mask, (w, h), read, aa=False) > 0.5
            lab[m] = NAMES.index(kind) + 1
        return lab

    def labels_png(self, template_id: str) -> bytes:
        from fullprint.layers import to_colours
        return draw.png(Image.fromarray(to_colours(self.labels(template_id))))

    def labels_legend(self) -> list[dict]:
        from fullprint.layers import NAMES, PALETTE
        return [{"value": 0, "piece": "none", "rgb": [0, 0, 0], "printable": False}] + [
            {"value": i + 1, "piece": n, "rgb": list(PALETTE[n][3]), "printable": PALETTE[n][1], "z": PALETTE[n][2]}
            for i, n in enumerate(NAMES)]

    def put_labels(self, template_id: str, body: dict, keep: np.ndarray | None = None) -> dict:
        """{image: PNG (data URL) in the palette's exact colours, black = not garment, publish?}: the hand-painted
        panel map becomes the template's pieces (pixel-exact masks), meshes, seams and light again. No AI call.
        The garment's soft silhouette is kept where the map agrees with it; where a person added or removed
        pixels the edge is theirs, hard."""
        from fullprint.auto import Auto
        from fullprint.layers import from_colours
        if not isinstance(body, dict) or not body.get("image"):
            raise AopError("image (the painted label map, PNG data URL) is required")
        t, d = self._load(template_id)
        rgb = np.asarray(self.read_image(t.image, d).convert("RGB"))
        h, w = rgb.shape[:2]
        painted = self.read_image(str(body["image"]))
        if painted.size != (w, h):
            raise AopError(f"the map is {painted.size[0]}x{painted.size[1]}, the photo {w}x{h}")
        lab = from_colours(np.asarray(painted.convert("RGB")))
        inside = lab > 0
        if not inside.any():
            raise AopError("the map has no garment pixel")
        if keep is None and not body.get("smoothSeams"):  # the person's editor (labels_apply passes smoothSeams)
            from fullprint import pixels as _px
            before = np.asarray(Image.open(d / "labels.png").convert("L"), np.int32) \
                if (d / "labels.png").is_file() else None
            _px.mark_person(d, before, lab.astype(np.int32))
        g = (np.asarray(Image.open(d / "garment.png").convert("L").resize((w, h)), np.float32) / 255
             if (d / "garment.png").is_file() else inside.astype(np.float32))
        g = g.copy()
        g[inside & (g < 0.5)] = 1.0   # added by hand
        g[~inside & (g >= 0.5)] = 0.0  # removed by hand
        g[~inside] *= cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8))[~inside]  # 1 px soft rim only
        auto = Auto(self, None)
        try:
            light = "mix" if (d / "white.png").is_file() and (d / "garment_white.png").is_file() else "image"
            report = auto.from_labels(template_id, lab, g, rgb, publish=bool(body.get("publish", True)), shading=light,
                                      smooth=bool(body.get("smoothSeams", False)), keep=keep)
        except ValueError as exc:
            raise AopError(str(exc))
        return {"id": template_id, "pieces": [s for s in auto.steps if s["step"] == "pieces"][0],
                "steps": auto.steps, "warnings": report.get("warnings", [])}

    # --- the pixel harness (fullprint/pixels.py): look, find, change the panel map px by px ------------------------
    def _pix(self, template_id: str, need_map: bool = True):
        """need_map False (aop_view / aop_pixels): before step 2 there is no panel map yet - an empty one (all none),
        so step 1's agent can zoom on original vs white (round 33: both answered 409 and it could not check the
        alignment the check doubted)."""
        from fullprint import pixels
        t, d = self._load(template_id)
        # After normalization white.png is authoritative; image.png is only a build copy and can be mid-write.
        src = "white.png" if (d / "white.png").is_file() else t.image
        photo = np.asarray(self.read_image(src, d).convert("RGB"))
        h, w = photo.shape[:2]
        try:
            lab = pixels.load_labels(d, (w, h))
        except pixels.PixelError as exc:
            if need_map:
                raise AopError(str(exc), 409)
            lab = np.zeros((h, w), np.uint8)
        return pixels, t, d, photo, lab

    def _lines(self, d, shape) -> np.ndarray | None:
        """seamlines.png (the stitches the image model traced, seam_lines) or None."""
        f = d / "seamlines.png"
        if not f.is_file():
            return None
        m = np.asarray(Image.open(f).convert("L"))
        return m if m.shape == tuple(shape[:2]) else None

    def seam_lines(self, template_id: str, provider: str = "", client=None, fresh: bool = False) -> dict:
        """The image model traces every sewn seam on the white photo (seamlines.py, Codex 0đ, ~60 s), saved as
        seamlines.png; labels_refine seam and labels_apply then follow it, the split check scores off_seam.
        `provider` empty: the setup page's image provider (as steps 1 and 2; it was always Codex)."""
        from fullprint import seamlines
        from fullprint.ai import codex as codex_mod
        pixels, t, d, photo, lab = self._pix(template_id)
        if client is None:
            client = self._ai_client(provider or self.settings()["image"]["provider"])
        with codex_mod.fresh(bool(fresh)):
            m, info = seamlines.draw(client, self._base(t, d, photo, "white") if (d / "white.png").is_file() else photo,
                                     lab, seamlines.PROMPT + prompt_rules.suffix(self.root, "seamlines"))
        Image.fromarray(m).save(d / "seamlines.png")
        return {**info, "file": "seamlines.png", "off_seam_px": int(seamlines.off_lines(lab, m).sum())}

    def seam_lines_job(self, template_id: str, provider: str = "", fresh: bool = False) -> dict:
        """seam_lines as a job (~60-120 s): jobs_wait for its result."""
        self._dir(template_id)
        return self.submit("seamlines", lambda _job: self.seam_lines(template_id, provider, fresh=fresh))

    def _skin_refs(self, t, d, photo: np.ndarray) -> list:
        """The other version of the photo the skin check must agree with: white.png only. After step 1 the white
        garment is the one truth (the user's rule) - original.png is never consulted, its garment outline differs."""
        return [self._base(t, d, photo, b) for b in ("white",) if (d / f"{b}.png").is_file()]

    def _base(self, t, d, photo: np.ndarray, base: str) -> np.ndarray:
        h, w = photo.shape[:2]
        if base == "photo":
            return photo
        if base in ("white", "original", "paint"):
            f = d / f"{base}.png"
            if not f.is_file():
                raise AopError(f"{base}.png: not in this template", 404)
            return np.asarray(Image.open(f).convert("RGB").resize((w, h), Image.LANCZOS if base != "paint" else Image.NEAREST))
        if base in ("garment", "alpha"):
            g = np.asarray(self.read_image(t.colorRegionMask.png, d).convert("L").resize((w, h))) \
                if isinstance(t.colorRegionMask, Png) else np.zeros((h, w), np.uint8)
            return np.repeat(g[..., None], 3, -1)
        if base in ("checker", "render"):
            prep = draw.prepare(t, Image.fromarray(photo), lambda n: self.read_image(n, d))
            img, _ = draw.render(prep, {"mode": "checker"}, self._design_reader)
            img = img if isinstance(img, Image.Image) else Image.fromarray(img)
            return np.asarray(img.convert("RGB").resize((w, h)))
        raise AopError("base: photo, white, original, paint, garment or checker")

    def light_layer(self, template_id: str, name: str) -> bytes:
        """The template's light as one RGBA layer of a 2D mockup (PNG, photo size): shadow = black with alpha 1 - shade,
        highlight = white with alpha = the highlight, both only on the garment (its soft edge)."""
        prep = self.prepared(template_id)
        g = np.clip(prep.garment, 0, 1)
        if name == "garment":  # the garment layer: the WHITE garment (step 1's result) cut out, alpha = the garment
            t, d = self._load(template_id)
            h, w = g.shape
            f = d / "white.png"
            rgb = np.asarray(Image.open(f).convert("RGB").resize((w, h), Image.LANCZOS)) if f.is_file() \
                else (np.clip(prep.photo, 0, 1) * 255 + 0.5).astype(np.uint8)
            rgba = np.dstack([rgb, (g * 255 + 0.5).astype(np.uint8)])
            buf = io.BytesIO()
            Image.fromarray(rgba, "RGBA").save(buf, "PNG", compress_level=3)
            return buf.getvalue()
        if name == "shadow":
            a, c = np.clip(1 - prep.shadow, 0, 1) * g, 0
        else:
            a, c = np.clip(prep.highlight, 0, 1) * g, 255
        rgba = np.zeros((*a.shape, 4), np.uint8)
        rgba[..., :3] = c
        rgba[..., 3] = (a * 255 + 0.5).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=False, compress_level=3)
        return buf.getvalue()

    def pixel_view(self, template_id: str, box=None, scale=None, base: str = "photo", fill: float = 0.0,
                   outline: bool = True, grid=None, marks=None, defects: bool = False,
                   seams: bool = False) -> tuple[bytes, dict]:
        """A zoomed look at the panel map (see pixels.view): PNG + how its px map to the photo. `seams`: the traced
        stitches (seamlines.png) and the middle line off_seam judges against, as dots."""
        pixels, t, d, photo, lab = self._pix(template_id, need_map=bool(defects or seams))
        sl = None
        if seams:
            from fullprint import seamlines
            lines = self._lines(d, lab.shape)
            if lines is None:
                raise AopError("seamlines.png: not in this template (seam_lines draws it)", 404)
            seated = seamlines.seat(lines, photo)
            jl = seamlines.judged_lines(lab, lines)
            sl = (lines > 0, jl, seamlines.judged_lines(lab, seated) & ~jl)
        try:
            dm = pixels.defect_maps(photo, lab, (lab > 0).astype(np.float32), self._skin_refs(t, d, photo),
                                    self._lines(d, lab.shape)) \
                if defects else None
            img, info = pixels.view(self._base(t, d, photo, base), lab, box, scale, float(fill), bool(outline), grid,
                                    marks, dm, sl)
        except pixels.PixelError as exc:
            raise AopError(str(exc))
        return pixels.png(img), info

    def pixel_info(self, template_id: str, points) -> list:
        pixels, t, d, photo, lab = self._pix(template_id, need_map=False)
        white = self._base(t, d, photo, "white") if (d / "white.png").is_file() else None
        g = self._base(t, d, photo, "garment")[..., 0].astype(np.float32) / 255
        if not isinstance(points, list) or not points:
            raise AopError("points: [[x, y], ...]")
        return pixels.pixel_info(photo, white, lab, g, points)

    def seam_graph(self, template_id: str, level=1, box=None, scale=None, base: str = "white",
                   image: bool = True) -> tuple[bytes | None, dict]:
        """The seam graph (seamgraph.py, the editor's "Lưới viền"): seams between pieces as lines with numbered
        points, the outline too. PNG (pixels.view + the lines) + the seams / nodes and the graph's version."""
        from fullprint import seamgraph
        pixels, t, d, photo, lab = self._pix(template_id)
        try:
            lv = seamgraph.level_of(level)
            g = seamgraph.Graph(lab, lv)
            h, w = lab.shape
            bx = pixels.box_of(box, w, h) if box is not None else None
            info = {"graph": g.describe(bx), "version": seamgraph.version(lab, lv),
                    "coords": "points are pixel CORNERS: x = 500 is the line between px 499 and 500"}
            if not image:
                return None, info
            img, vi = pixels.view(self._base(t, d, photo, base), lab, box, scale, 0.0, True, None, None, None)
            info = {**vi, **info}
            seamgraph.draw(img, info, g, pixels.RULER)
        except (pixels.PixelError, seamgraph.GraphError) as exc:
            raise AopError(str(exc))
        return pixels.png(img), info

    def seam_graph_edit(self, template_id: str, ops: list, level=1, version: str | None = None,
                        note: str = "") -> dict:
        """Move seams of the graph (seamgraph.Graph.run): points, inserted points, whole lines, end nodes, outline
        lines too. Saved with undo (labels_undo); `version` from seam_graph guards against a changed map."""
        from fullprint import seamgraph
        pixels, t, d, photo, lab = self._pix(template_id)
        with self._edit_lock(template_id):
            try:
                lv = seamgraph.level_of(level)
                if version and version != seamgraph.version(lab, lv):
                    raise AopError("the panel map (or level) changed since that seam_graph: look again", 409)
                g = seamgraph.Graph(lab, lv)
                out, per_op = g.run(ops)
            except seamgraph.GraphError as exc:
                raise AopError(str(exc))
            changed = int((out != lab).sum())
            depth = pixels.save_labels(d, out, note or f"seam graph x{len(ops)}") if changed else None
        return {"changed_px": changed, "px_per_op": per_op, "undo_depth": depth, "applied": False,
                "outline_px_changed": int(((out > 0) != (lab > 0)).sum()),
                "version": seamgraph.version(out, lv),
                "seams": [{k: v for k, v in sm.items() if k != "points"} | {"n_points": len(sm["points"])}
                          for sm in seamgraph.Graph(out, lv).describe()["seams"]] if changed else None}

    def border_tour(self, template_id: str, what: str = "all", page: int = 0, tile: int = 64, scale: float = 5.0,
                    base: str = "white", defects: bool = False, flagged: bool = False) -> tuple[bytes, dict]:
        """Every border of the garment zoomed in pages of 16 (tour.py): what = all | outline | seams; flagged =
        only where a check flags px (with a margin). One call shows what a person sees scanning the outline."""
        from fullprint import tour
        pixels, t, d, photo, lab = self._pix(template_id)
        if what not in ("all", "outline", "seams"):
            raise AopError("what: all | outline | seams")
        dm = pixels.defect_maps(photo, lab, (lab > 0).astype(np.float32), self._skin_refs(t, d, photo),
                                self._lines(d, lab.shape)) if (defects or flagged) else None
        focus = None
        if flagged:
            import cv2
            anyd = np.zeros(lab.shape, np.uint8)
            for m in dm.values():
                anyd |= m.astype(np.uint8)
            focus = cv2.dilate(anyd, np.ones((15, 15), np.uint8)) > 0
        boxes = tour.tour_boxes(lab, what, int(tile), focus)
        pages = max(1, (len(boxes) + tour.PER_PAGE - 1) // tour.PER_PAGE)
        page = max(0, min(int(page), pages - 1))
        sel = boxes[page * tour.PER_PAGE:(page + 1) * tour.PER_PAGE]
        n0 = page * tour.PER_PAGE
        img = tour.sheet(self._base(t, d, photo, base), lab, sel, float(scale), 0.0, dm if defects else None,
                         [f"#{n0 + i + 1}  x{b[0]}-{b[2]} y{b[1]}-{b[3]}" for i, b in enumerate(sel)])
        return pixels.png(img), {"page": page, "pages": pages, "tiles": len(boxes),
                                 "boxes": {n0 + i + 1: b for i, b in enumerate(sel)}}

    # --- the person's marks (circled in the pixel editor: "this is wrong") -------------------------------------------
    def marks(self, template_id: str, open_only: bool = False) -> list:
        _, d = self._load(template_id)
        f = d / "marks.json"
        items = json.loads(f.read_text()) if f.is_file() else []
        return [m for m in items if not m.get("done")] if open_only else items

    def _save_marks(self, d, items) -> None:
        (d / "marks.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))

    def mark_add(self, template_id: str, box, note: str = "", chat: str | None = None) -> dict:
        _, d = self._load(template_id)
        if not (isinstance(box, list) and len(box) == 4):
            raise AopError("box: [x0, y0, x1, y1] photo px")
        x0, y0, x1, y1 = (int(round(float(v))) for v in box)
        m = {"id": uuid.uuid4().hex[:8], "box": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
             "note": str(note or "")[:500], "created": time.time(), "done": False}
        if chat:
            m["chat"] = chat  # the chat message it came with
        with self._edit_lock(template_id):
            items = self.marks(template_id)
            items.append(m)
            self._save_marks(d, items)
        return m

    def mark_update(self, template_id: str, mark_id: str, done: bool | None = None, reply: str | None = None,
                    delete: bool = False) -> dict:
        _, d = self._load(template_id)
        with self._edit_lock(template_id):
            items = self.marks(template_id)
            m = next((x for x in items if x["id"] == mark_id), None)
            if m is None:
                raise AopError(f"no mark {mark_id}", 404)
            if delete:
                items.remove(m)
            else:
                if done is not None:
                    m["done"] = bool(done)
                if reply is not None:
                    m["reply"] = str(reply)[:1000]
            self._save_marks(d, items)
        return {"deleted": mark_id} if delete else m

    # --- the detail page's chat (fullprint/chat.py): the agent fixes what the person asks -----------------------------
    def chat(self, template_id: str) -> dict:
        from fullprint import chat
        self._load(template_id)
        return chat.view(self, template_id)

    def chat_send(self, template_id: str, body: dict) -> dict:
        from fullprint import chat
        self._load(template_id)
        marks = body.get("marks") or []
        if not isinstance(marks, list) or len(marks) > 30:
            raise AopError("marks: up to 30 [{box: [x0, y0, x1, y1], note}]")
        try:
            return chat.send(self, template_id, body.get("text", ""), str(body.get("step") or ""), marks)
        except ValueError as exc:
            raise AopError(str(exc)) from None
        except (PermissionError, RuntimeError) as exc:
            raise AopError(str(exc), 409) from None

    def chat_stop(self, template_id: str) -> dict:
        from fullprint import chat
        return {"stopped": chat.stop(template_id)}

    def chat_clear(self, template_id: str) -> dict:
        from fullprint import chat
        self._load(template_id)
        try:
            return chat.clear(self, template_id)
        except RuntimeError as exc:
            raise AopError(str(exc), 409) from None

    def marks_view(self, template_id: str, scale: float | None = None, base: str = "white",
                   defects: bool = True) -> tuple[bytes, dict]:
        """The open marks zoomed side by side (the mark in a yellow frame, 40% margin round it)."""
        from fullprint import tour
        pixels, t, d, photo, lab = self._pix(template_id)
        items = self.marks(template_id, open_only=True)
        h, w = lab.shape
        boxes, frames, labels = [], [], []
        for i, m in enumerate(items):
            x0, y0, x1, y1 = m["box"]
            side = max(x1 - x0, y1 - y0, 24)
            pad = int(side * 0.4) + 6
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            half = side // 2 + pad
            boxes.append([max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half)])
            frames.append(m["box"])
            labels.append(f"#{i + 1} {m['id']}: {m['note'][:40]}")
        dm = pixels.defect_maps(photo, lab, (lab > 0).astype(np.float32), self._skin_refs(t, d, photo),
                                self._lines(d, lab.shape)) if defects and boxes else None
        sc = scale or (min(8.0, max(2.0, 320 / max((b[2] - b[0]) for b in boxes))) if boxes else 4.0)
        img = tour.sheet(self._base(t, d, photo, base), lab, boxes, float(sc), 0.0, dm, labels, frames)
        return pixels.png(img), {"marks": items, "scale": sc}

    def pixel_issues(self, template_id: str, k: int = 12) -> tuple[list, bytes]:
        """Where the map looks wrong (pixels.issues) + an overview with the boxes numbered."""
        pixels, t, d, photo, lab = self._pix(template_id)
        g = (lab > 0).astype(np.float32)
        found = pixels.issues(photo, lab, g, int(k), white=self._skin_refs(t, d, photo), lines=self._lines(d, lab.shape))
        img, _ = pixels.view(photo, lab, None, None, 0.0, True, False, [{"box": f["box"]} for f in found])
        return found, pixels.png(img)

    def labels_edit(self, template_id: str, ops: list, note: str = "") -> dict:
        pixels, t, d, photo, lab = self._pix(template_id)
        if not isinstance(ops, list) or not ops:
            raise AopError("ops: a non-empty list")
        with self._edit_lock(template_id):
            bases = {"photo": photo}
            if (d / "white.png").is_file():
                bases["white"] = self._base(t, d, photo, "white")
            try:
                out, report = pixels.edit(lab, ops, bases)
            except pixels.PixelError as exc:
                raise AopError(str(exc))
            depth = pixels.save_labels(d, out, note or f"edit {len(ops)} ops")
        return {"ops": report, "changed_px": int((out != lab).sum()), "undo_depth": depth, "applied": False}

    def labels_refine(self, template_id: str, box, method: str = "snap", piece=None, radii=None, band: int = 6,
                      client=None, provider: str = "codex", other=None, grow: bool = False,
                      use_lines: bool = True) -> dict:
        """snap (borders onto the photo's edges) | grabcut (piece vs the rest, by colour) | repaint (the image model
        repaints the zoomed box: one AI call)."""
        pixels, t, d, photo, lab = self._pix(template_id)
        info = {}
        try:
            if method == "snap":
                out = pixels.refine_snap(lab, photo, box, tuple(radii or (6, 3)))
            elif method == "grabcut":
                if piece is None:
                    raise AopError("grabcut needs the piece to decide")
                out = pixels.refine_grabcut(lab, photo, box, piece, int(band))
            elif method == "seam":
                if piece is None:
                    raise AopError("seam needs the piece (and optionally `other`, the neighbour)")
                lines = self._lines(d, lab.shape) if use_lines else None
                gd = None
                if lines is not None:
                    from fullprint.seamlines import guide
                    gd = guide(lines, lab)
                out = pixels.refine_seam(lab, photo, box, piece, other, int(band) if band != 6 else (12 if gd is not None else 20),
                                         near=0.1 if grow or gd is not None else 0.3, grow=bool(grow), guide=gd)
                info["followed"] = "seamlines" if gd is not None else "photo grooves"
                out = pixels.smooth_borders(out, box)  # the snapped line follows the groove px by px: no steps
            elif method == "outline":
                out = pixels.snap_outline(lab, photo, box, 3 if band == 6 else int(band))
            elif method == "smooth":
                out = (pixels.smooth_borders(lab, box) if band == 6
                       else pixels.smooth_outline(pixels.smooth_seams(lab, box, float(band)), box))
            elif method == "repaint":
                if client is None:
                    client = self._ai_client(provider)
                out, info = pixels.refine_repaint(client, lab, photo, box,
                                                   rules=prompt_rules.suffix(self.root, "split"))
            else:
                raise AopError("method: snap, grabcut, seam, outline, smooth or repaint")
        except pixels.PixelError as exc:
            raise AopError(str(exc))
        with self._edit_lock(template_id):
            depth = pixels.save_labels(d, out, f"refine {method} {box}")
        return {"method": method, "changed_px": int((out != lab).sum()), "undo_depth": depth, "applied": False, **info}

    def labels_drag(self, template_id: str, piece: str, drags: list, radius: float = 20, only: list | None = None,
                    note: str = "") -> dict:
        """Drag a piece's border: drags [{from: [x, y], to: [x, y], radius?}] photo px, each moving the border within
        its drag area (radius px round `from`, fading to the rim) - see pixels.drag. Saved with undo."""
        pixels, t, d, photo, lab = self._pix(template_id)
        if not isinstance(drags, list) or not drags:
            raise AopError("drags: [{from: [x, y], to: [x, y], radius?}]")
        with self._edit_lock(template_id):
            out = lab
            try:
                for g in drags:
                    out = pixels.drag(out, piece, g["from"], g["to"], float(g.get("radius", radius)), only)
                # a drag leaves steps where its area ends: the seams it touched made smooth again
                xs = [c for g in drags for c in (g["from"][0], g["to"][0])]
                ys = [c for g in drags for c in (g["from"][1], g["to"][1])]
                rr = max(float(g.get("radius", radius)) for g in drags) + 12
                out = pixels.smooth_borders(out, [min(xs) - rr, min(ys) - rr, max(xs) + rr, max(ys) + rr])
            except (KeyError, TypeError):
                raise AopError("each drag: {from: [x, y], to: [x, y], radius?}")
            except pixels.PixelError as exc:
                raise AopError(str(exc))
            depth = pixels.save_labels(d, out, note or f"drag {piece} x{len(drags)}")
        return {"changed_px": int((out != lab).sum()), "undo_depth": depth, "applied": False}

    def labels_undo(self, template_id: str) -> dict:
        from fullprint import pixels
        _, d = self._load(template_id)
        with self._edit_lock(template_id):
            try:
                return pixels.undo(d)
            except pixels.PixelError as exc:
                raise AopError(str(exc), 409)

    def labels_apply(self, template_id: str, publish: bool = True) -> dict:
        """Rebuild the pieces, meshes, seams and light from the edited labels.png (as PUT labels does)."""
        from fullprint.layers import to_colours
        pixels, t, d, photo, lab = self._pix(template_id)
        lines = self._lines(d, lab.shape)
        keep = pixels.hand_zone(d, lab)  # changed by hand since the last build: neither snapped nor harnessed
        saved = False
        if lines is not None:  # every seam between two pieces onto the stitches the image model traced
            from fullprint import seamlines
            snapped = seamlines.snap_all(seamlines.extend_bands(lab, lines), photo, lines)
            if keep is not None:
                snapped = np.where(keep, lab, snapped)
            if (snapped != lab).any():
                with self._edit_lock(template_id):
                    pixels.save_labels(d, snapped, "labels_apply: seams onto seamlines")
                lab = snapped
                saved = True
        if not saved:  # one undo step per apply (with the build mark of that moment): labels_undo lands just before it
            with self._edit_lock(template_id):
                pixels.save_labels(d, lab, "labels_apply")
        buf = io.BytesIO()
        Image.fromarray(to_colours(lab)).save(buf, "PNG")
        return self.put_labels(template_id, {"image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                                             "publish": publish, "smoothSeams": True}, keep=keep)

    # --- the automatic build ----------------------------------------------------------------------------------------------
    def auto_job(self, template_id: str, provider: str = "", review_rounds: int = 0, publish: bool = True,
                 client=None, method: str = "paint", whiten: bool = True) -> dict:
        """Build the template from its photo alone (fullprint/auto.py), as a job: the AI reads the photo, then
        segment, pieces, meshes, seams, shading, an optional AI review, publish. Paid by the provider's calls."""
        self._dir(template_id)
        if not 0 <= int(review_rounds) <= 3:
            raise AopError("review_rounds: 0..3")
        if method not in ("paint", "outline"):
            raise AopError("method: paint or outline")
        provider = provider or self.settings()["image"]["provider"]
        if client is None:
            client = self._ai_client(provider)

        def fn(job_id):
            from fullprint.auto import Auto
            job = self._jobs[job_id]
            job["progress"] = []
            state = {"status": "running", "job": job_id, "provider": provider, "started": time.time(), "steps": []}
            self._save_auto(template_id, state)

            def log(step):
                job["progress"].append(step)
                state["steps"].append(step)
                self._save_auto(template_id, state)

            try:
                result = Auto(self, client, log=log, whiten=whiten).run(template_id, int(review_rounds), publish,
                                                                        method=method)
            except Exception as exc:
                msg = exc.message if isinstance(exc, AopError) else str(exc)
                state.update(status="failed", error=msg[:300], finished=time.time())
                self._save_auto(template_id, state)
                if isinstance(exc, ValueError):
                    raise AopError(str(exc)) from None
                raise
            reviews = [s for s in result["auto"]["steps"] if s["step"].startswith("review")]
            state.update(status="done", finished=time.time(), score=reviews[-1].get("score") if reviews else None,
                         cost_usd=result["auto"]["cost_usd"])
            self._save_auto(template_id, state)
            return result

        return self.submit("auto", fn)

    # --- batch --------------------------------------------------------------------------------------------------------------
    def batch(self, calls: list) -> list:
        """Run [{op, args}] in order (stop at the first failure): op = one of OPS. Answers [{op, ok, result | error}]."""
        if not isinstance(calls, list) or len(calls) > 100:
            raise AopError("calls: a list of up to 100 {op, args}")
        ops = {
            "template_create": lambda a: self.create_template(a),
            "template_update": lambda a: self.update_template(a["template_id"], a["fields"]),
            "segment_subject": lambda a: self.segment(a["template_id"], a.get("rect"), a.get("include"),
                                                      a.get("exclude"), a.get("exclude_skin", True)),
            "piece_add": lambda a: self.add_piece(a["template_id"], {k: v for k, v in a.items() if k != "template_id"}),
            "piece_update": lambda a: self.update_piece(a["template_id"], a["piece"],
                                                        {k: v for k, v in a.items() if k not in ("template_id", "piece")}),
            "piece_delete": lambda a: self.delete_piece(a["template_id"], a["piece"]),
            "shading_extract": lambda a: self.extract_shading(a["template_id"], a.get("strength", 1.0),
                                                              a.get("base_percentile", 99.0)),
            "mesh_build": lambda a: self.build_mesh(a["template_id"], a["piece"], a.get("density", 24)),
            "pins_set": lambda a: self.set_pins(a["template_id"], a["piece"], a["pins"], a.get("anchor_outline")),
            "seam_link": lambda a: self.link_seam(a["template_id"], a["a"], a["b"], a.get("tol"), a.get("between")),
            "piece_placement_set": lambda a: self.set_placement(a["template_id"], a["piece"],
                                                                {k: v for k, v in a.items()
                                                                 if k in ("rotate", "scale", "offset", "grain")}),
            "template_publish": lambda a: self.publish(a["template_id"], a.get("note", "")),
        }
        out = []
        for call in calls:
            op = call.get("op") if isinstance(call, dict) else None
            if op not in ops:
                out.append({"op": op, "ok": False, "error": f"op: one of {sorted(ops)}"})
                break
            try:
                result = ops[op](call.get("args") or {})
                out.append({"op": op, "ok": True, "result": _brief(result)})
            except (AopError, KeyError) as exc:
                out.append({"op": op, "ok": False, "error": exc.message if isinstance(exc, AopError)
                            else f"missing argument {exc}"})
                break
        return out

    # --- jobs ---------------------------------------------------------------------------------------------------------------
    def submit(self, kind: str, fn, own_thread: bool = False) -> dict:
        job_id = uuid.uuid4().hex[:16]
        job = {"id": job_id, "kind": kind, "status": "queued", "created": time.time(), "ms": None, "error": None,
               "result": None}
        with self._lock:
            self._jobs[job_id] = job
            while len(self._jobs) > KEEP_JOBS:
                old, _ = self._jobs.popitem(last=False)
                shutil.rmtree(self.root / "jobs" / old, ignore_errors=True)

        def run():
            job["status"] = "running"
            t0 = time.perf_counter()
            try:
                job["result"] = fn(job_id)
                job["status"] = "done"
            except AopError as exc:
                job["status"], job["error"] = "failed", exc.message
            except Exception as exc:  # noqa: BLE001 - the job reports it
                job["status"], job["error"] = "failed", f"{type(exc).__name__}: {exc}"
            job["ms"] = round((time.perf_counter() - t0) * 1000, 1)

        if own_thread:  # a long job that itself starts jobs (the agent run): off the pool, so they still get workers
            from concurrent.futures import Future
            fut = Future()

            def go():
                run()
                fut.set_result(None)
            threading.Thread(target=go, name=f"aop-{kind}", daemon=True).start()
            job["_future"] = fut
        else:
            job["_future"] = self._pool.submit(run)
        return self.job(job_id)

    def job(self, job_id: str) -> dict:
        job = self._jobs.get(job_id)
        if job is None:
            raise AopError("job not found", 404)
        return {k: v for k, v in job.items() if not k.startswith("_")}

    def wait(self, job_id: str, timeout: float = 30) -> dict:
        job = self._jobs.get(job_id)
        if job is None:
            raise AopError("job not found", 404)
        try:
            job["_future"].result(timeout=max(0.0, min(float(timeout), 300)))
        except Exception:  # noqa: BLE001 - a timeout answers the job as it is
            pass
        return self.job(job_id)

    def job_file(self, job_id: str, name: str) -> Path:
        self.job(job_id)
        path = (self.root / "jobs" / job_id / name).resolve()
        if not path.is_relative_to((self.root / "jobs" / job_id).resolve()) or not path.is_file():
            raise AopError("file not found", 404)
        return path

    def render_job(self, req: dict) -> dict:
        def fn(job_id):
            data, ms = self.render(req)
            d = self.root / "jobs" / job_id
            d.mkdir(parents=True, exist_ok=True)
            (d / "mockup.png").write_bytes(data)
            return {"files": [{"name": "mockup.png"}], "render_ms": round(ms, 1)}

        return self.submit("render", fn)

    def print_job(self, req: dict) -> dict:
        self._request(req)  # a bad request is refused at once, not as a failed job
        return self.submit("print-files", lambda job_id: self.print_files(req, job_id))

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def _brief(result):
    """A batch step's answer without the bulky parts (the polygon / pieces list stay)."""
    if isinstance(result, dict):
        return {k: v for k, v in result.items() if k not in ("size",)}
    return result


def _max_size(req: dict) -> int | None:
    value = req.get("maxSize")
    if value is None:
        return None
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise AopError("maxSize: a number of px")
    if not 64 <= value <= 8192:
        raise AopError("maxSize: 64..8192")
    return value


def _errors(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'template'}: {e['msg']}" for e in exc.errors()[:8])
