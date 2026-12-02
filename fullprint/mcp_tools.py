"""The AOP MCP tools, a thin wrapper over `service.Service` (no logic of their own). `preview` and `mockup_render`
answer the image itself, so an agent can look at what it made. 0đ: nothing here calls an AI.

`register(server, get_service, guard)`: `guard(ctx, fn)` runs the sync `fn()` for an allowed caller (the
standalone server: an optional token; `mockgen service`: the staff JWT and its permission) and turns a refusal
into a tool error."""
import io
import json
from typing import Any, Awaitable, Callable

from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.utilities.types import Image
from mcp.types import TextContent, ToolAnnotations
from PIL import Image as PILImage

from fullprint.service import AopError, Service

READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
INSTRUCTIONS = """AOP (all-over-print / cut-and-sew) mockups, 0đ. From one garment photo:
1. `template_create` {image_url} -> `segment_subject` (garment vs background; give a rect around the garment)
   -> `preview` overlay=garment to check it.
2. `piece_add` per piece (code F/B/L/R/collar/cuff, a rough outline polygon in photo px, snap=true moves it onto the
   edges; z = draw order, higher in front: an arm crossing the body gets a higher z than F) -> `preview`
   overlay=masks. Printable pieces get a mesh at once (`mesh_build` to change its density).
3. `seam_link` neighbours (between = the seam's two end points) -> `shading_extract` (works for any colour).
4. Look at `preview` overlay=checker (or checker+grid): where the checker should bend into a fold, `template_locate`
   the photo point to get its piece uv, then `pins_set` [{src: uv, dst: [x, y]}] and look again; repeat.
   `piece_placement_set` rotates / scales / offsets a piece on the design (the pattern direction of a sleeve).
5. `template_publish` -> `mockup_render` (returns the image) / `print_files_render` (a job) -> `jobs_wait`.
`batch` runs several edit steps in one call.

PIXEL HARNESS (after `template_auto`, the panel map labels.png: every photo px is one panel or none):
look  `aop_issues` (numbered boxes of likely defects, worst first) -> `aop_view` a box zoomed until each photo px is
      a visible block (scale 8-24 for a ~40-100 px box), base photo / white / garment / checker, fill to tint the
      panels; borders are drawn on the pixel edges, the ruler gives photo coordinates -> `aop_pixels` for exact
      values at points.
fix   `labels_edit` exact shapes (rect / polygon / circle / line / pixels / fill, `only` to touch just some labels),
      `labels_refine` snap (borders onto the photo's edges) | grabcut (a piece vs the rest by colour) | repaint (the
      image model repaints the zoomed box), `labels_undo`. Look again after every change.
done  `labels_apply` rebuilds pieces, meshes, seams, light and publishes; then `mockup_render` to check."""

TOOLS = ("template_auto", "template_create", "preview", "mockup_render", "print_files_render", "jobs_wait", "template_get",
         "segment_subject", "piece_add", "piece_update", "piece_delete", "shading_extract", "mesh_build", "pins_set",
         "seam_link", "piece_placement_set", "template_locate", "template_publish", "batch",
         "aop_view", "aop_pixels", "aop_issues", "labels_edit", "labels_refine", "labels_undo", "labels_apply")

Guard = Callable[[Context, Callable[[], Any]], Awaitable[Any]]


def _image(data: bytes, quality: int = 88) -> Image:
    """A PNG as a JPEG for the agent (a fraction of the size; the PNG stays on the REST API)."""
    img = PILImage.open(io.BytesIO(data)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image(data=buf.getvalue(), format="jpeg")


def register(server, get_service: Callable[[], Service], guard: Guard) -> None:
    async def call(ctx: Context, fn):
        try:
            return await guard(ctx, fn)
        except AopError as exc:
            raise ToolError(json.dumps({"status": exc.status, "error": exc.message})) from None

    @server.tool(annotations=WRITE)
    async def template_create(ctx: Context, template: dict | None = None, image_url: str | None = None,
                              template_id: str | None = None, name: str | None = None) -> dict:
        """Register an AOP template: `template` = {id?, name?, image, colorRegionMask?: "auto"|"layers"|polygon,
        layers: [{piece, printable?, mask?: polygon|{png}, mesh?: {cols, rows, points: [[x,y]...] photo px row-major,
        uv | uvQuad | uvRect on the flat pattern}}], shading?, sizes?: {S: 0.94, ...}}; or only `image_url` (a photo
        whose pieces come later). Image sources: data: URL or public http(s) URL. Returns its id, the seams the
        meshes share (jump 0 = continuous) and warnings. The same id replaces the template."""
        body = {"template": template} if template is not None else {"imageUrl": image_url, "id": template_id,
                                                                     "name": name}
        return await call(ctx, lambda: get_service().create_template(body))

    @server.tool(annotations=READ)
    async def preview(ctx: Context, template_id: str, overlay: str = "checker", max_size: int = 1024,
                      version: str = "draft") -> Image:
        """A template's preview image: checker (the numbered test checkerboard over every printable piece; its cells
        must run on across the seams and bend with the pins), checker+grid, grid (meshes, seam vertices yellow,
        pins as white dots with an arrow from where they pulled), masks (visible part of each piece, with z),
        garment (the segmented region) or shading."""
        data = await call(ctx, lambda: get_service().preview(template_id, overlay, max_size, version))
        return _image(data)

    @server.tool(annotations=READ)
    async def mockup_render(ctx: Context, template_id: str, design: dict, color: str | None = None,
                            max_size: int = 1024, version: str | None = None,
                            displace: float | None = None) -> list[Image | TextContent]:
        """Render a mockup and return the image. `design`: {mode: "pattern", image, tile? (pattern units per tile,
        default 20), offset?} | {mode: "artwork", image, rect? [x,y,w,h] on the pattern, fit? cover|contain} |
        {mode: "perPiece", pieces: {F: image, L: image, ...}}; image = data: URL or public http(s) URL. `color`:
        the garment colour (hex, default white) where nothing is printed. `version`: draft or a published number
        (default the latest published, else the draft). `displace`: px the print follows the fabric texture."""
        req = {"templateId": template_id, "design": design, "color": color, "maxSize": max_size, "version": version,
               "displace": displace}
        data, ms = await call(ctx, lambda: get_service().render(req))
        return [_image(data), TextContent(type="text", text=json.dumps({"render_ms": round(ms, 1)}))]

    @server.tool(annotations=WRITE)
    async def print_files_render(ctx: Context, template_id: str, design: dict, size: str | None = None,
                                 dpi: float = 150, wait_s: float = 20, version: str | None = None) -> dict:
        """Start the print files of a design (a job): one RGBA PNG per printable piece, flat, at `dpi`, graded to
        `size` (one of the template's sizes). Waits up to `wait_s` s; then poll `jobs_wait`. Files:
        GET <api>/jobs/<id>/files/<name>."""
        req = {"templateId": template_id, "design": design, "size": size, "dpi": dpi, "version": version}

        def go():
            svc = get_service()
            job = svc.print_job(req)
            return svc.wait(job["id"], wait_s) if wait_s else job

        return await call(ctx, go)

    # --- editing (phase 2 / 3) ---------------------------------------------------------------------------------------------
    @server.tool(annotations=READ)
    async def template_get(ctx: Context, template_id: str, version: str = "draft") -> dict:
        """The template JSON (pieces with outline / mesh / pins / placement, seams, versions)."""
        def go():
            t = get_service().template(template_id, version)
            for layer in t.get("layers", []):  # the meshes are long: their size only
                m = layer.get("mesh")
                if m and "base" in m:
                    layer["mesh"] = {"kind": "tri", "vertices": len(m["base"]), "triangles": len(m["triangles"]),
                                     "density": m.get("density")}
            return t
        return await call(ctx, go)

    @server.tool(annotations=WRITE)
    async def segment_subject(ctx: Context, template_id: str, rect: list[float] | None = None,
                              include: list[list[list[float]]] | None = None,
                              exclude: list[list[list[float]]] | None = None, exclude_skin: bool = True) -> dict:
        """Garment vs background (GrabCut). `rect` [x, y, w, h]: the garment is inside it (leave trousers out);
        `include` / `exclude`: polygons that surely are / are not garment. Saved as the garment region."""
        return await call(ctx, lambda: get_service().segment(template_id, rect, include, exclude, exclude_skin))

    @server.tool(annotations=WRITE)
    async def piece_add(ctx: Context, template_id: str, piece: str, polygon: list[list[float]], code: str | None = None,
                        printable: bool | None = None, z: float | None = None, snap: bool = True,
                        snap_radius: float = 10, density: float = 24) -> dict:
        """Add a piece: `polygon` its outline in photo px (rough is fine with snap=true), `code` F/B/L/R/collar/
        cuff/hem/hood/pocket/other, `z` draw order (higher = in front). Printable pieces get a mesh (`density` px)."""
        body = {"piece": piece, "polygon": polygon, "code": code, "z": z, "snap": snap, "snapRadius": snap_radius,
                "density": density}
        if printable is not None:
            body["printable"] = printable
        return await call(ctx, lambda: get_service().add_piece(template_id, {k: v for k, v in body.items()
                                                                              if v is not None}))

    @server.tool(annotations=WRITE)
    async def piece_update(ctx: Context, template_id: str, piece: str, polygon: list[list[float]] | None = None,
                           snap: bool = False, printable: bool | None = None, z: float | None = None,
                           code: str | None = None, anchor_outline: bool | None = None,
                           density: float | None = None) -> dict:
        """Change a piece: a new outline (rebuilds its mesh, keeps its pins, drops its seam links), z, printable,
        code, anchor_outline (the solve keeps the outline in place), density."""
        body = {"polygon": polygon, "printable": printable, "z": z, "code": code, "anchorOutline": anchor_outline,
                "density": density}
        body = {k: v for k, v in body.items() if v is not None}
        if polygon is not None and snap:
            body["snap"] = True
        return await call(ctx, lambda: get_service().update_piece(template_id, piece, body))

    @server.tool(annotations=WRITE)
    async def piece_delete(ctx: Context, template_id: str, piece: str) -> dict:
        """Remove a piece (and its seam links)."""
        return await call(ctx, lambda: get_service().delete_piece(template_id, piece))

    @server.tool(annotations=WRITE)
    async def shading_extract(ctx: Context, template_id: str, strength: float = 1.0,
                              base_percentile: float = 99.0) -> dict:
        """Shadow (multiply) + highlight (screen) maps from the photo's garment (any garment colour)."""
        return await call(ctx, lambda: get_service().extract_shading(template_id, strength, base_percentile))

    @server.tool(annotations=WRITE)
    async def mesh_build(ctx: Context, template_id: str, piece: str, density: float = 24) -> dict:
        """(Re)build a piece's triangle mesh fitted to its outline, edges about `density` px."""
        return await call(ctx, lambda: get_service().build_mesh(template_id, piece, density))

    @server.tool(annotations=WRITE)
    async def pins_set(ctx: Context, template_id: str, piece: str, pins: list[dict],
                       anchor_outline: bool | None = None) -> dict:
        """Replace a piece's pins [{src: [u, v] (piece uv, from template_locate), dst: [x, y] (photo px)}] and solve
        (as-rigid-as-possible, jointly with the pieces seamed to it). The design point `src` is drawn at `dst`; the
        outline stays put unless anchor_outline=false. Then look at preview overlay=checker."""
        return await call(ctx, lambda: get_service().set_pins(template_id, piece, pins, anchor_outline))

    @server.tool(annotations=WRITE)
    async def seam_link(ctx: Context, template_id: str, a: str, b: str, between: list[list[float]] | None = None,
                        tol: float | None = None) -> dict:
        """Link the shared edge of pieces a and b (both meshed): their seam vertices become one, identical after
        every solve. `between` [[x, y], [x, y]]: the seam's two ends (photo px), so only that stretch is linked."""
        return await call(ctx, lambda: get_service().link_seam(template_id, a, b, tol, between))

    @server.tool(annotations=WRITE)
    async def piece_placement_set(ctx: Context, template_id: str, piece: str, rotate: float | None = None,
                                  scale: float | None = None, offset: list[float] | None = None,
                                  grain: float | None = None) -> dict:
        """Place a piece on the design canvas: `rotate` degrees (90 = the pattern runs along a hanging sleeve),
        `scale`, `offset` [x, y] canvas units; `grain` the fabric grain (degrees). Seams report the jump it makes."""
        body = {k: v for k, v in {"rotate": rotate, "scale": scale, "offset": offset, "grain": grain}.items()
                if v is not None}
        return await call(ctx, lambda: get_service().set_placement(template_id, piece, body))

    @server.tool(annotations=READ)
    async def template_locate(ctx: Context, template_id: str, x: float, y: float) -> dict:
        """The front-most printable piece at photo pixel (x, y) and its piece uv there: a pin's `src`."""
        return await call(ctx, lambda: get_service().locate(template_id, x, y))

    @server.tool(annotations=WRITE)
    async def template_publish(ctx: Context, template_id: str, note: str = "") -> dict:
        """Freeze the draft as the next version (locked). Renders use the latest published version by default."""
        return await call(ctx, lambda: get_service().publish(template_id, note))

    @server.tool(annotations=WRITE)
    async def batch(ctx: Context, calls: list[dict]) -> dict:
        """Run several edit steps in order, stopping at the first failure: [{op, args}] with op one of
        template_create, template_update, segment_subject, piece_add, piece_update, piece_delete, shading_extract,
        mesh_build, pins_set, seam_link, piece_placement_set, template_publish (args as the tools, with
        template_id)."""
        return await call(ctx, lambda: {"results": get_service().batch(calls)})

    # --- the pixel harness -------------------------------------------------------------------------------------------
    @server.tool(annotations=READ)
    async def aop_view(ctx: Context, template_id: str, box: list[float] | None = None, scale: float | None = None,
                       base: str = "photo", fill: float = 0.0, outline: bool = True, grid: bool | None = None,
                       marks: list[dict] | None = None, defects: bool = False) -> list[Image | TextContent]:
        """Look at the panel map, zoomed. `box` [x0, y0, x1, y1] photo px (x1, y1 exclusive; default the whole photo),
        `scale` screen px per photo px (default: fit ~1100 px; >= 8 draws a pixel grid). `base`: photo (what the
        mockup is drawn on), white (the AI's white garment), original, paint (the AI's flat-colour map), garment
        (alpha) or checker (a test render). Panel borders are drawn ON the pixel edges in the panel's colour, white
        where garment meets not-garment; `fill` 0-1 tints each px with its panel colour. A ruler on top / left gives
        photo coordinates. `marks` [{box, text}] frames boxes. `defects`: paint the px each `aop_issues` check
        counts (fringe red, uncovered yellow, bleed cyan, jagged magenta, off_edge orange, skin_in green) - to see
        exactly what it flags, and whether it is right. Returns the PNG (lossless) and the mapping."""
        data, info = await call(ctx, lambda: get_service().pixel_view(template_id, box, scale, base, fill, outline,
                                                                       grid, marks, defects))
        return [Image(data=data, format="png"), TextContent(type="text", text=json.dumps(info))]

    @server.tool(annotations=READ)
    async def aop_pixels(ctx: Context, template_id: str, points: list[list[float]]) -> dict:
        """Exact values at photo px [[x, y], ...] (up to 200): panel, photo RGB, the white photo's RGB, garment alpha,
        skin or not, edge strength (Sobel on LAB), the panels of its 3x3 neighbourhood."""
        return await call(ctx, lambda: {"points": get_service().pixel_info(template_id, points)})

    @server.tool(annotations=READ)
    async def aop_issues(ctx: Context, template_id: str, k: int = 12) -> list[Image | TextContent]:
        """Where the panel map looks wrong, worst first: boxes with the px count of each kind - fringe (old cloth
        left outside), uncovered (cloth left out), bleed (wall / skin coloured over), jagged (staircases, spurs, any
        border), off_edge (a border beside the photo's edge instead of on it), skin_in (skin labelled garment).
        Measured on pixels, no AI; it misses what pixels cannot tell - look at each box with `aop_view`. Returns an
        overview with the boxes numbered and the list."""
        found, data = await call(ctx, lambda: get_service().pixel_issues(template_id, k))
        return [_image(data), TextContent(type="text", text=json.dumps({"issues": found}))]

    @server.tool(annotations=WRITE)
    async def labels_edit(ctx: Context, template_id: str, ops: list[dict], note: str = "") -> dict:
        """Change the panel map exactly, ops in order: {piece: F|B|L|R|collar|cuff|hem|hood|pocket|none, and one of
        rect [x0,y0,x1,y1] | polygon [[x,y]...] (px whose centre is inside) | circle [x, y, r] | line [[x,y]...]
        (+ width) | pixels [[x,y]...] | fill [x, y] (the 4-connected region of that px's panel) | grow n (the piece
        grown by n px inside `box`, smooth; n < 0 shrinks it, the px going to `to`, default none) | match (a magic wand in
        `box`: {base: photo|white, rgb, tol} px near a colour, or {base: white, white_below: 190} px the image model
        did NOT whiten - not cloth; + connected_to [x, y]), only?: [labels it
        may overwrite, e.g. ["none"]], box?: clip}. Saved at once with undo (`labels_undo`); the mockup changes
        after `labels_apply`."""
        return await call(ctx, lambda: get_service().labels_edit(template_id, ops, note))

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True))
    async def labels_refine(ctx: Context, template_id: str, box: list[float], method: str = "snap",
                            piece: str | None = None, radii: list[int] | None = None, band: int = 6) -> dict:
        """Let the photo decide inside `box`: snap = every border moved onto the photo's edges nearby (guided
        filter, radii px coarse to fine, default [6, 3]); grabcut = `piece` against everything else, by colour, in a
        +-band px strip round its border; repaint = the image model repaints the box zoomed to ~1024 px as a panel
        map (one AI call, ~45 s; Codex costs 0đ), then snap. Undo with `labels_undo`."""
        return await call(ctx, lambda: get_service().labels_refine(template_id, box, method, piece, radii, band))

    @server.tool(annotations=WRITE)
    async def labels_undo(ctx: Context, template_id: str) -> dict:
        """Step back one edit / refine of the panel map."""
        return await call(ctx, lambda: get_service().labels_undo(template_id))

    @server.tool(annotations=WRITE)
    async def labels_apply(ctx: Context, template_id: str, publish: bool = True) -> dict:
        """Rebuild the template from the edited panel map: pieces (pixel-exact masks), meshes, seams, light (~10 s,
        no AI), and publish. Then `mockup_render` to see it."""
        return await call(ctx, lambda: get_service().labels_apply(template_id, publish))

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True))
    async def template_auto(ctx: Context, template_id: str, provider: str = "codex", review_rounds: int = 0,
                            publish: bool = True, wait_s: float = 0) -> dict:
        """Paid (AI calls): build a template from its photo alone - the AI reads the photo (pieces, z, things in
        front, seams), then segment, meshes, seams, shading, `review_rounds` AI checks, publish. A job (1-5 min):
        poll `jobs_wait`; its `progress` lists the steps done. Ask the user before calling it."""
        def go():
            svc = get_service()
            job = svc.auto_job(template_id, provider, review_rounds, publish)
            return svc.wait(job["id"], wait_s) if wait_s else job
        return await call(ctx, go)

    @server.tool(annotations=READ)
    async def jobs_wait(ctx: Context, job_id: str, timeout_s: float = 30) -> dict:
        """Wait up to `timeout_s` s (max 300) for a job; returns it (status queued / running / done / failed,
        result files, error, ms)."""
        return await call(ctx, lambda: get_service().wait(job_id, timeout_s))
