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
from fullprint import geometry, printfile, segment
from fullprint import render as draw
from fullprint.template import CODES, Block, Layer, Pin, Placement, Png, Template, TriMesh, warnings

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
MAX_SOURCE_BYTES = 25 * 1024 * 1024
FETCH_TIMEOUT = 20
KEEP_JOBS = 200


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
            design = {**design, **self._print_crops(prep.template, design.get("kind"))}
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
        if name not in spec.get("files", []):
            raise AopError("file not found", 404)
        return self.root / "print-templates" / kind / name

    def print_designs(self, kind: str | None = None) -> list[dict]:
        return printfile.list_designs(self.root, kind)

    def add_print_design(self, body: dict) -> dict:
        """{kind, name?, image: a data / http URL of the whole canvas}: a design into the library."""
        kind = str(body.get("kind") or "")
        spec = self.print_template(kind)
        if not body.get("image"):
            raise AopError("image is required")
        img = self.read_image(str(body["image"]))
        W, H = spec["canvas"]
        if abs(img.width / img.height / (W / H) - 1) > 0.03:
            raise AopError(f"the design must have the template's shape ({W}x{H}); it is {img.width}x{img.height}")
        return printfile.save_design(self.root, kind, str(body.get("name") or "")[:80], img)

    def delete_print_design(self, design_id: str) -> dict:
        if not printfile.delete_design(self.root, design_id):
            raise AopError("design not found", 404)
        return {"deleted": design_id}

    def print_design_file(self, design_id: str, small: bool = False) -> Path:
        f = printfile.design_file(self.root, design_id, small)
        if not f:
            raise AopError("design not found", 404)
        return f

    def _print_crops(self, t, kind: str | None = None) -> dict:
        """{kind, crops: {piece: [x, y, w, h]}, maps: {piece: (g, g, 2)}} as fractions of the canvas: each piece's box
        of the template and, for the body and sleeves, the fit of the template's seam outline onto the piece
        (printfile.fit_map, remembered by the piece's flat mesh)."""
        pieces = [layer.piece for layer in t.layers if layer.printable]
        kind = kind or t.printKind or printfile.guess_kind(pieces)
        spec = self.print_template(kind)
        W, H = spec["canvas"]
        crops = printfile.crops(spec, pieces)
        maps = {}
        for layer in t.layers:
            if layer.piece not in crops or layer.mesh is None:
                continue
            g = layer.printGrid
            x, y, w, h = crops[layer.piece]
            if g is not None and g.kind == kind:  # fitted in step 3 (by hand or an agent)
                st = draw._memo("grid", [g.model_dump_json(), json.dumps(layer.mesh.model_dump(mode="json"))],
                                lambda layer=layer, g=g: printfile.grid_map(np.asarray(g.points), g.cols, g.rows,
                                                                            layer.mesh))
                maps[layer.piece] = (st * (w, h) + (x, y)) / (W, H)
                continue
            if layer.piece not in printfile.FIT_PIECES:
                continue
            m = draw._memo("fit", [kind, layer.piece, json.dumps(getattr(layer.mesh, "rest", None)), json.dumps(crops[layer.piece]),
                                   json.dumps(spec["pieces"], sort_keys=True)],
                           lambda layer=layer: printfile.fit_maps(spec, [layer], crops).get(layer.piece, False))
            if m is not False:
                maps[layer.piece] = m / (W, H)
        return {"kind": kind, "crops": {p: [x / W, y / H, w / W, h / H] for p, (x, y, w, h) in crops.items()},
                "maps": maps}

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
        cols = int(cols or (g.cols if g else 6))
        rows = int(rows or (g.rows if g else 8))
        if not (1 <= cols <= 40 and 1 <= rows <= 40):
            raise AopError("cols, rows: 1..40")
        side = {"F": "front", "B": "back", "L": "lsleeve", "R": "rsleeve"}.get(piece)
        auto = printfile.auto_grid(spec["pieces"].get(side) if side else None, crops[piece], layer.mesh, piece,
                                   cols, rows)
        saved = g is not None and (g.cols, g.rows) == (cols, rows)
        return {"kind": kind, "name": spec.get("name") or printfile.KIND_NAMES.get(kind, kind), "piece": piece,
                "canvas": spec["canvas"], "crop": crops[piece], "cols": cols, "rows": rows,
                "points": [list(p) for p in g.points] if saved else auto.round(2).tolist(),
                "auto": auto.round(2).tolist(), "saved": saved}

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
            layer.printGrid = PrintGrid(kind=kind, cols=int(body.get("cols") or 0), rows=int(body.get("rows") or 0),
                                        points=[(float(p[0]), float(p[1])) for p in body.get("points") or []])
            return {"piece": piece, "saved": True}
        return self._edit(template_id, fn)

    # --- the pixel label map (step 2 by hand) ---------------------------------------------------------------------------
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

    def put_labels(self, template_id: str, body: dict) -> dict:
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
        g = (np.asarray(Image.open(d / "garment.png").convert("L").resize((w, h)), np.float32) / 255
             if (d / "garment.png").is_file() else inside.astype(np.float32))
        g = g.copy()
        g[inside & (g < 0.5)] = 1.0   # added by hand
        g[~inside & (g >= 0.5)] = 0.0  # removed by hand
        g[~inside] *= cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8))[~inside]  # 1 px soft rim only
        auto = Auto(self, None)
        try:
            light = "mix" if (d / "white.png").is_file() and (d / "garment_white.png").is_file() else "image"
            report = auto.from_labels(template_id, lab, g, rgb, publish=bool(body.get("publish", True)), shading=light)
        except ValueError as exc:
            raise AopError(str(exc))
        return {"id": template_id, "pieces": [s for s in auto.steps if s["step"] == "pieces"][0],
                "steps": auto.steps, "warnings": report.get("warnings", [])}

    # --- the pixel harness (fullprint/pixels.py): look, find, change the panel map px by px ------------------------
    def _pix(self, template_id: str):
        from fullprint import pixels
        t, d = self._load(template_id)
        photo = np.asarray(self.read_image(t.image, d).convert("RGB"))
        h, w = photo.shape[:2]
        try:
            lab = pixels.load_labels(d, (w, h))
        except pixels.PixelError as exc:
            raise AopError(str(exc), 409)
        return pixels, t, d, photo, lab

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
                   outline: bool = True, grid=None, marks=None, defects: bool = False) -> tuple[bytes, dict]:
        """A zoomed look at the panel map (see pixels.view): PNG + how its px map to the photo."""
        pixels, t, d, photo, lab = self._pix(template_id)
        try:
            white = self._base(t, d, photo, "white") if defects and (d / "white.png").is_file() else None
            dm = pixels.defect_maps(photo, lab, (lab > 0).astype(np.float32), white) if defects else None
            img, info = pixels.view(self._base(t, d, photo, base), lab, box, scale, float(fill), bool(outline), grid,
                                    marks, dm)
        except pixels.PixelError as exc:
            raise AopError(str(exc))
        return pixels.png(img), info

    def pixel_info(self, template_id: str, points) -> list:
        pixels, t, d, photo, lab = self._pix(template_id)
        white = self._base(t, d, photo, "white") if (d / "white.png").is_file() else None
        g = self._base(t, d, photo, "garment")[..., 0].astype(np.float32) / 255
        if not isinstance(points, list) or not points:
            raise AopError("points: [[x, y], ...]")
        return pixels.pixel_info(photo, white, lab, g, points)

    def pixel_issues(self, template_id: str, k: int = 12) -> tuple[list, bytes]:
        """Where the map looks wrong (pixels.issues) + an overview with the boxes numbered."""
        pixels, t, d, photo, lab = self._pix(template_id)
        g = (lab > 0).astype(np.float32)
        white = self._base(t, d, photo, "white") if (d / "white.png").is_file() else None
        found = pixels.issues(photo, lab, g, int(k), white=white)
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
                      client=None, provider: str = "codex") -> dict:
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
            elif method == "repaint":
                if client is None:
                    from fullprint.ai import PROVIDERS, available, make_client
                    if provider not in PROVIDERS or not available().get(provider):
                        raise AopError(f"provider {provider} is not set up on this server")
                    client = make_client(provider)
                out, info = pixels.refine_repaint(client, lab, photo, box)
            else:
                raise AopError("method: snap, grabcut or repaint")
        except pixels.PixelError as exc:
            raise AopError(str(exc))
        with self._edit_lock(template_id):
            depth = pixels.save_labels(d, out, f"refine {method} {box}")
        return {"method": method, "changed_px": int((out != lab).sum()), "undo_depth": depth, "applied": False, **info}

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
        _, t, d, photo, lab = self._pix(template_id)
        buf = io.BytesIO()
        Image.fromarray(to_colours(lab)).save(buf, "PNG")
        return self.put_labels(template_id, {"image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                                             "publish": publish})

    # --- the automatic build ----------------------------------------------------------------------------------------------
    def auto_job(self, template_id: str, provider: str = "codex", review_rounds: int = 0, publish: bool = True,
                 client=None, method: str = "paint", whiten: bool = True) -> dict:
        """Build the template from its photo alone (fullprint/auto.py), as a job: the AI reads the photo, then
        segment, pieces, meshes, seams, shading, an optional AI review, publish. Paid by the provider's calls."""
        self._dir(template_id)
        if not 0 <= int(review_rounds) <= 3:
            raise AopError("review_rounds: 0..3")
        if method not in ("paint", "outline"):
            raise AopError("method: paint or outline")
        if client is None:
            from fullprint.ai import PROVIDERS, available, make_client
            if provider not in PROVIDERS:
                raise AopError(f"provider: one of {list(PROVIDERS)}")
            if not available().get(provider):
                raise AopError(f"provider {provider} is not set up on this server (API key / sign-in)")
            client = make_client(provider)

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
    def submit(self, kind: str, fn) -> dict:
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
