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

WAIT_MAX = 55.0  # s: leave room for transport / tool overhead below the client's timeout
# 75 s still timed out in round 36. Return the running job with its id and poll it again; never start a second job.


def _w(s: float) -> float:
    return min(float(s or 0), WAIT_MAX)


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

PIXEL HARNESS (after `template_auto`, the panel map labels.png: every photo px is one panel or none). After step 1 the
white photo is the only truth: judge and fix borders on base photo / white, never line them up with `original`.
look  `aop_issues` (numbered boxes of likely defects, worst first) -> `aop_view` a box zoomed until each photo px is
      a visible block (scale 8-24 for a ~40-100 px box), base photo / white / garment / checker, fill to tint the
      panels; borders are drawn on the pixel edges, the ruler gives photo coordinates -> `aop_pixels` for exact
      values at points.
fix   `labels_drag` a border from a point on it to where it belongs within a radius (the usual fix),
      `labels_edit` exact shapes (rect / polygon / circle / line / pixels / fill, `only` to touch just some labels),
      `labels_refine` snap (borders onto the photo's edges) | grabcut (a piece vs the rest by colour) | repaint (the
      image model repaints the zoomed box), `labels_undo`. Look again after every change.
      A long border off its line (a seam off the stitches, the outline off the cloth): `seam_graph` (the borders as
      lines with numbered points) -> `seam_graph_edit` move / insert points or a whole line, with the view's `version`.
done  `labels_apply` rebuilds pieces, meshes, seams, light and publishes; then `mockup_render` to check.

THREE STEPS, ONE AT A TIME (each checked before the next; the skill fullprint-mockup):
1 white  `step_white` (job, Codex 0đ) -> `jobs_wait` -> `step_check` step=white (numbers + original | white | left
         print in red). Not ok: run it again.
2 split  `step_split` (job, keeps step 1's white) -> `step_check` step=split -> fix with the pixel harness above.
3 grid   ONE PIECE PER RUN: `grid_auto` piece -> `grid_check` (numbers per side + the numbered template laid on the
         piece: green = template seam, red = piece edge, magenta = piece px the grid misses) -> `grid_edit` ops
         (snap / move / affine / smooth / set on blocks of nodes c/r) -> `grid_check` again; `grid_undo`.
         From a reference: `grid_reference_brief` (read the photo, write notes; skill fullprint-grid-reference) ->
         `grid_reference` notes=... once per template (job: the image model dresses the white garment in
         the numbered squares) -> per piece `grid_reference_view` (reference | now, rulers) -> read where each label
         sits on the reference -> `grid_labels` mode=bend [{label, x, y}] bends the fit through them; a piece whose
         labels are not used: `grid_reference_skip` with the reason. Every F / B / L / R needs one of the two, or
         `scores` step=reference fails.
         `grid_reset` drops a saved grid (back to the machine's fit).
         A cap (crown, brim): `cap_pose` turns / shapes the solid the print lies on (yaw, pitch, roll, a, c, tilt, bend), no point edits.
REVIEW   `scores` (every step, pass 95) -> `print_review` (the numbered squares as they print on the whole garment or a
         piece / box, print defects tinted and numbered worst first) -> zoom into each spot and each seam."""

TOOLS = ("step_white", "step_split", "step_check", "grid_auto", "grid_check", "grid_edit", "grid_undo",
         "grid_reference", "grid_reference_diff", "grid_reference_brief", "grid_reference_lesson", "prompt_rules", "sleeve_view", "grid_reference_view", "grid_labels", "grid_reference_skip", "grid_reset", "cap_pose", "print_review", "scores", "template_auto", "template_create", "preview", "mockup_render", "print_files_render", "jobs_wait", "template_get",
         "segment_subject", "piece_add", "piece_update", "piece_delete", "shading_extract", "mesh_build", "pins_set",
         "seam_link", "piece_placement_set", "template_locate", "template_publish", "batch",
         "aop_view", "aop_pixels", "aop_issues", "labels_edit", "labels_refine", "labels_drag", "seam_graph", "seam_graph_edit", "labels_undo", "labels_apply", "seam_lines", "border_tour", "user_marks", "mark_done", "agent_feedback")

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
        {mode: "perPiece", pieces: {F: image, L: image, ...}} | {mode: "printFile", image} (a whole print-template
        canvas laid through step 3's fit); image = data: URL, public http(s) URL, print-design:<id> (the design
        library) or print-template:<kind>/numbered.jpg (the numbered test squares). `color`:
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
        `size` (one of the template's sizes). A printFile design (a whole print-template canvas): canvas.png (the
        file the printer takes) and each piece cut from it by the template's cut line, whole, at the design's own
        resolution (nothing from the photo; dpi / size do not apply). Waits up to `wait_s` s; then poll `jobs_wait`. Files:
        GET <api>/jobs/<id>/files/<name>."""
        req = {"templateId": template_id, "design": design, "size": size, "dpi": dpi, "version": version}

        def go():
            svc = get_service()
            job = svc.print_job(req)
            return svc.wait(job["id"], _w(wait_s)) if wait_s else job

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
                       marks: list[dict] | None = None, defects: bool = False,
                       seams: bool = False) -> list[Image | TextContent]:
        """Look at the panel map, zoomed. `box` [x0, y0, x1, y1] photo px (x1, y1 exclusive; default the whole photo),
        `scale` screen px per photo px (default: fit ~1100 px; >= 8 draws a pixel grid). `base`: photo (what the
        mockup is drawn on; after step 1 it is the white garment), white (the AI's white garment), original (the photo
        as uploaded: for step 1's check only, never to place a border), paint (the AI's flat-colour map), garment
        (alpha) or checker (a test render). Panel borders are drawn ON the pixel edges in the panel's colour, white
        where garment meets not-garment; `fill` 0-1 tints each px with its panel colour. A ruler on top / left gives
        photo coordinates. `marks` [{box, text}] frames boxes. `defects`: paint the px each `aop_issues` check
        counts (fringe red, uncovered yellow, bleed cyan, jagged magenta, off_edge orange, skin_in green) - to see
        exactly what it flags, and whether it is right. `seams`: dots on the stitches the image model traced
        (seamlines.png, light blue) and, bright green, the middle line `off_seam` judges each piece / piece border
        against, orange where that line moves onto the photo's own narrow stitch groove (seamlines.seat): a border
        on the green OR the orange line is not flagged. A flag left where you see the groove elsewhere: say so with
        both positions (agent_feedback kind=check). Returns the PNG (lossless) and the mapping."""
        data, info = await call(ctx, lambda: get_service().pixel_view(template_id, box, scale, base, fill, outline,
                                                                       grid, marks, defects, seams))
        return [Image(data=data, format="png"), TextContent(type="text", text=json.dumps(info))]

    @server.tool(annotations=READ)
    async def border_tour(ctx: Context, template_id: str, what: str = "all", page: int = 0, tile: int = 64,
                          scale: float = 5.0, base: str = "white", defects: bool = False,
                          flagged: bool = False) -> list[Image | TextContent]:
        """Scan EVERY border at once, like a person running their eyes along the outline: boxes `tile` px square
        that together cover the whole garment outline (what=outline), every seam between pieces (seams) or both
        (all), zoomed `scale`x, 16 per page, numbered, ordered round the garment, rulers in photo px. Page through
        (`pages` in the reply) and note every tile that looks wrong - then aop_view / fix those boxes. defects =
        paint what the checks flag; flagged = only tiles where a check flags px. Use it BEFORE reporting a step done."""
        data, info = await call(ctx, lambda: get_service().border_tour(template_id, what, page, tile, scale, base,
                                                                        defects, flagged))
        return [Image(data=data, format="png"), TextContent(type="text", text=json.dumps(info))]

    @server.tool(annotations=READ)
    async def user_marks(ctx: Context, template_id: str, defects: bool = True) -> list[Image | TextContent]:
        """The spots the person circled in the pixel editor ("this is wrong", with an optional note), open ones
        only: each zoomed with its mark in a yellow frame. Fix each, then mark_done (with a short reply)."""
        data, info = await call(ctx, lambda: get_service().marks_view(template_id, defects=defects))
        return [Image(data=data, format="png"), TextContent(type="text", text=json.dumps(info, ensure_ascii=False))]

    @server.tool(annotations=WRITE)
    async def mark_done(ctx: Context, template_id: str, mark_id: str, reply: str = "") -> dict:
        """Close one of the person's marks after fixing it; `reply` (what you did) shows in the editor."""
        return await call(ctx, lambda: get_service().mark_update(template_id, mark_id, done=True, reply=reply))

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
                            piece: str | None = None, radii: list[int] | None = None, band: int = 6,
                            other: str | None = None, grow: bool = False, use_lines: bool = True) -> dict:
        """Let the photo decide inside `box`: snap = every border moved onto the photo's edges nearby (guided
        filter, radii px coarse to fine, default [6, 3]); grabcut = `piece` against everything else, by colour, in a
        +-band px strip round its border; seam = the border between `piece` and `other` (default every other
        piece) moved onto the stitch line (the darkest thin line within +-band px, default 20, smoothed along the
        seam): use it on every piece / piece seam (armholes, collar) - the image model draws them 5-25 px off;
        when the template has seamlines.png (tool seam_lines: the stitches the image model traced) seam follows
        those instead (band 12 default; the middle of twin stitch rows), use_lines false = the photo's grooves;
        the collar: piece collar, other F, band 12, grow true (the border only moves out onto the topstitch line;
        the neck shadow inside is darker and would pull it in);
        outline = the garment's outline put where the white photo's colour changes (cloth incl. its dark
        contour vs skin / wall, +-band px, default 3; blends stay), then smoothed - labels_apply runs it too;
        smooth = piece / piece seams (sigma 5) and the garment outline (sigma 2) in the box made smooth (steps,
        teeth, notches, islands; band = the seams' sigma px). seam, labels_drag and labels_apply smooth on their own, so a seam
        never stays ragged (aop_issues kind `ragged`, counted in the step 2 score);
        repaint = the image model repaints the box zoomed to ~1024 px as a panel
        map (one AI call, ~45 s; Codex costs 0đ), then snap. Undo with `labels_undo`."""
        return await call(ctx, lambda: get_service().labels_refine(template_id, box, method, piece, radii, band, other=other,
                                                                       grow=grow, use_lines=use_lines))

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True))
    async def seam_lines(ctx: Context, template_id: str, fresh: bool = False, wait_s: float = 0) -> dict:
        """The image model (Codex, 0đ, ~60 s) traces every sewn seam on the white garment in red; put back into the
        photo's frame (optical flow, `moved_px` ~1) and saved as seamlines.png. On a white garment a seam between two
        white panels has almost no edge, the model still sees the stitches. After it: labels_refine seam follows the
        lines, labels_apply moves every piece / piece seam onto them, the split score counts `off_seam` (border > 3 px
        from a traced seam). Run it once after step 2 (fresh = draw again, not the cache); look at it with aop_view
        defects (off_seam). A job: jobs_wait for its result."""
        def go():
            svc = get_service()
            job = svc.seam_lines_job(template_id, fresh=bool(fresh))
            return svc.wait(job["id"], _w(wait_s)) if wait_s else job
        return await call(ctx, go)

    @server.tool(annotations=WRITE)
    async def labels_drag(ctx: Context, template_id: str, piece: str, drags: list[dict], radius: float = 20,
                          only: list[str] | None = None, note: str = "") -> dict:
        """Drag one piece's border like the editor's push tool: drags [{from: [x, y], to: [x, y], radius?}] in photo
        px. `from` = a point ON the border where it is wrong (read it off `aop_view`'s ruler), `to` = where that
        border point belongs; radius = the drag area (px round `from`, the move fades to 0 at its rim; default 20,
        the drag must be < 0.6 x radius). Only `piece`'s border moves (the neighbour gives / takes); `only` limits
        what it may overwrite (e.g. ["none"]). Several drags along a border = a smooth pull. Look with aop_view
        after; undo with labels_undo; labels_apply when done."""
        return await call(ctx, lambda: get_service().labels_drag(template_id, piece, drags, radius, only, note))

    @server.tool(annotations=READ)
    async def seam_graph(ctx: Context, template_id: str, level: int = 1, box: list[float] | None = None,
                         scale: float | None = None, base: str = "white") -> list[Image | TextContent]:
        """The borders as LINES with draggable points (the pixel editor's "Lưới viền", key N): each seam between pieces
        S<id> in its colour, the garment outline (white, `outline: true`; it starts from the white garment and can be
        moved too), points numbered 0.., nodes N<id> (green diamond = a seam end that slides along the outline,
        orange = moves freely). level 0-3 = few / medium / many / most points (more where it bends). Points are pixel CORNERS (x = 500 is the line between px 499 and 500). Then seam_graph_edit with
        the reply's `version`. box / scale zoom like aop_view."""
        data, info = await call(ctx, lambda: get_service().seam_graph(template_id, level, box, scale, base))
        return [Image(data=data, format="png"), TextContent(type="text", text=json.dumps(info, ensure_ascii=False))]

    @server.tool(annotations=WRITE)
    async def seam_graph_edit(ctx: Context, template_id: str, ops: list[dict], level: int = 1,
                              version: str | None = None, note: str = "") -> dict:
        """Move seams as lines (after seam_graph, same level, its `version`). ops in order:
        {seam, i, to: [x, y]} move point i | {seam, insert: [x, y], to?: [x, y]} add a point on the line nearest
        `insert` (and move it) | {seam, delete: i} | {seam, points: [[x, y], ...]} the whole line between its two
        end nodes | {seam, corner: i, on?: true} point i a corner (straight spans either side) or, on: false, a
        smooth point | {seam, smooth: true} / {smooth: "all" | [ids]} the line(s) as smooth curves through their points
        (removes a jagged px staircase; "all" also clears 1-px specks) | {node, to: [x, y], free?} move a node (a slide node stays on the outline unless free: true; a
        junction drags every line on it). `seam` is any line id, outline too. The px between the old and new line
        take the side's piece (a third piece never changes); between two unmoved points a line keeps its exact px
        path, so a moved point changes only the border next to it; edited spans are smooth curves through the points
        (straight beside corner points). Seam / point ids can change after an edit: seam_graph again (the reply lists the seams, no points). Undo with
        labels_undo; labels_apply when done (it smooths and snaps seams: aop_view after)."""
        return await call(ctx, lambda: get_service().seam_graph_edit(template_id, ops, level, version, note))

    @server.tool(annotations=WRITE)
    async def labels_undo(ctx: Context, template_id: str) -> dict:
        """Step back one edit / refine of the panel map."""
        return await call(ctx, lambda: get_service().labels_undo(template_id))

    @server.tool(annotations=WRITE)
    async def labels_apply(ctx: Context, template_id: str, publish: bool = True) -> dict:
        """Rebuild the template from the edited panel map: piece / piece seams smoothed first (the result's
        `seams_smoothed_px`), pieces (pixel-exact masks), meshes, seams, light (~10 s, no AI), and publish. Then `mockup_render` to see it."""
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
            return svc.wait(job["id"], _w(wait_s)) if wait_s else job
        return await call(ctx, go)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True))
    async def step_white(ctx: Context, template_id: str, provider: str | None = None, wait_s: float = 0,
                         fresh: bool = False) -> dict:
        """Step 1 alone: the AI turns the garment into plain white fabric (white.png, ~40-60 s). provider: default the
        setup page's (Codex, 0đ); ask before a paid one. fresh: draw anew - the same ask otherwise returns the cached
        picture. A job: `jobs_wait`, then `step_check` step=white."""
        def go():
            svc = get_service()
            job = svc.step_white_job(template_id, provider, fresh)
            return svc.wait(job["id"], _w(wait_s)) if wait_s else job
        return await call(ctx, go)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True))
    async def step_split(ctx: Context, template_id: str, provider: str | None = None, wait_s: float = 0,
                         fresh: bool = False, reuse_paint: bool = False) -> dict:
        """Step 2 alone: the AI paints the panel map over step 1's white photo (kept), then the layers, pieces, meshes,
        seams and light are built and published (~60 s). fresh: paint anew (not the cached map of the same ask).
        reuse_paint: no image call, build again from the saved map (paint.png) - after a build / harness change.
        A job: `jobs_wait`, then `step_check` step=split."""
        def go():
            svc = get_service()
            job = svc.step_split_job(template_id, provider, True, fresh, reuse_paint)
            return svc.wait(job["id"], _w(wait_s)) if wait_s else job
        return await call(ctx, go)

    @server.tool(annotations=READ)
    async def step_check(ctx: Context, template_id: str, step: str) -> list[Image | TextContent]:
        """Check a build step. white: lined up with the photo, colour / print marks left (original | white | left in
        red). split: the panels and the pixel harness's issues (overview, numbered boxes worst first)."""
        def go():
            svc = get_service()
            if step == "white":
                return svc.white_check(template_id), svc.white_view(template_id)
            if step == "split":
                found, png = svc.pixel_issues(template_id)
                return svc.split_check(template_id), png
            raise AopError("step: white | split")
        info, png = await call(ctx, go)
        return [_image(png), TextContent(type="text", text=json.dumps(info, ensure_ascii=False))]

    @server.tool(annotations=WRITE)
    async def grid_auto(ctx: Context, template_id: str, piece: str, cols: int | None = None,
                        rows: int | None = None, snap: bool | None = None) -> list[Image | TextContent]:
        """Step 3, one piece (F, B, L, R, collar, cuffL, hem...): the machine's fit of the print template saved as the
        piece's grid; with snap (default: the setup page's grid.auto_snap, off) its seam is also pulled onto the
        piece's edge in passes of 130 / 40 / 20 px, each kept only if better. Returns its check and picture (as grid_check). Default lattice 15 x 19 (bands 24 x 4)."""
        def go():
            svc = get_service()
            info = svc.grid_auto(template_id, piece, cols, rows, snap)
            return info, svc.grid_view(template_id, piece)
        info, (png, view) = await call(ctx, go)
        return [_image(png), TextContent(type="text", text=json.dumps({**info, "view": view}, ensure_ascii=False))]

    @server.tool(annotations=READ)
    async def grid_check(ctx: Context, template_id: str, piece: str,
                         box: list[float] | None = None) -> list[Image | TextContent]:
        """Step 3, one piece: the template's numbered squares laid on the piece by its grid. Green = the template's
        seam (a band: its box edge), red = the piece's edge, magenta = piece px the grid misses, lattice lines with
        every 5th labelled c<i> / r<j>. Numbers: coverage, folds, stretch, the seam's offset from the edge (median,
        p90) and per side (right, bottom, ... with the worst photo px), issues, ok. `view` maps the picture to photo
        px (photo = box origin + px / scale). `box` [x0, y0, x1, y1] photo px: a close look at part of the piece
        (nodes at a corner, a fold)."""
        def go():
            svc = get_service()
            return svc.grid_check(template_id, piece), svc.grid_view(template_id, piece, box)
        info, (png, view) = await call(ctx, go)
        return [_image(png), TextContent(type="text", text=json.dumps({**info, "view": view}, ensure_ascii=False))]

    @server.tool(annotations=WRITE)
    async def grid_edit(ctx: Context, template_id: str, piece: str, ops: list[dict]) -> list[Image | TextContent]:
        """Edit one piece's grid, save it (publish) and check it again. Each op acts on a block of lattice nodes
        `cols` [c0, c1], `rows` [r0, r1] (node indices, inclusive, as labelled; default all) with a soft `falloff`
        (cells, default 2):
          {op: snap, max_px?: 30}  the seam inside the block moves onto the piece's nearest edge (the fix to try
                                   first, side by side)
          {op: move, dx, dy}       shift the block (photo px; + right / down)
          {op: affine, scale?, rotate? (deg, + clockwise), dx?, dy?, center? [x, y]}
          {op: smooth, strength?: 0.5, edges?: false}  unkink (edges: border nodes too, along the border)
          {op: set, nodes: [[c, r, x, y], ...]}  single nodes exactly at photo px (a corner, a fold at the border)
          {op: bend, axis: rows|cols, amount}  bow every row (column) of the block symmetrically, its ends kept:
                                   the middle moves off the chord by amount x the chord (+ down / right; 0.03-0.1);
                                   a dome's rows, a brim's curve
          {op: spread, axis: rows|cols, amount}  symmetric stretch along every row (column), ends kept: the middle
                                   cells x (1 + amount), the end cells x (1 - amount) (-0.95..0.95); a view that
                                   foreshortens the sides
          {op: straighten, axis: rows|cols, amount?: 1}  take away this share (0..1) of every row's (column's)
                                   bow, ends kept: rows bent where they should run straight
          {op: dome, amount}       a ball under the block: > 0 swells it (middle cells bigger, those toward the
                                   block's ellipse smaller, as a sphere seen face on), < 0 pinches (-0.9..0.9; 0.2-0.5);
                                   the ellipse and outside it stay. A cap's crown, a chest, a rounded shoulder
          {op: cover, max_px?: 8}  nudge the block's nodes (no falloff) while the piece px left bare drop and no
                                   fold appears: a band's tips, a corner the fit leaves bare (try it before `set`)
        bend / spread / straighten / dome on a block under 16 cells across first split every cell of the lattice
        (smoothly, up to 80 cells) so the lines curve, not just the nodes moving apart: the op's report then has
        `lattice` [cols, rows], and the c / r numbers change (look again before the next op).
        An unknown key is an error. `grid_undo` steps back."""
        def go():
            svc = get_service()
            info = svc.grid_edit(template_id, piece, ops)
            return info, svc.grid_view(template_id, piece)
        info, (png, view) = await call(ctx, go)
        return [_image(png), TextContent(type="text", text=json.dumps({**info, "view": view}, ensure_ascii=False))]

    @server.tool(annotations=WRITE)
    async def grid_undo(ctx: Context, template_id: str, piece: str) -> dict:
        """Step back one grid_auto / grid_edit of the piece (up to 30)."""
        return await call(ctx, lambda: get_service().grid_undo(template_id, piece))

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True))
    async def grid_reference(ctx: Context, template_id: str, notes: str | None = None, provider: str | None = None,
                             wait_s: float = 0, mode: str = "dress", fresh: bool = False,
                             view: str | None = None) -> dict:
        """Step 3's reference picture, once per template: the image model (Codex, 0đ - it only draws) dresses step
        1's white garment in the print template's numbered squares (grid_ref.png, ~60-120 s). `notes`: what you read
        on this photo (grid_reference_brief; skill fullprint-grid-reference), added to the prompt and kept (omit:
        the kept notes). mode=refine: the model is given the machine's print instead (seams already right) and only
        makes it look real (folds, light) - its picture keeps the measured geometry; check with grid_reference_diff.
        view: front | back | side (kept with the notes; default: back when the photo has B and no F, else front)
        - what the general rules say the body and sleeves show. fresh=true: draw anew (the same ask otherwise returns the cached picture). A job: `jobs_wait`, then
        grid_reference_view to look at it."""
        def go():
            svc = get_service()
            job = svc.grid_reference_job(template_id, provider, notes, mode, fresh, view)
            return svc.wait(job["id"], _w(wait_s)) if wait_s else job
        return await call(ctx, go)

    @server.tool(annotations=READ)
    async def grid_reference_diff(ctx: Context, template_id: str) -> list[Image | TextContent]:
        """How far the reference picture moved the print from the machine's (optical flow, px per piece; tint green
        0 -> red 30+ px, arrows = where squares went). Refine-mode pictures should stay within a few px except at
        folds; a whole piece shifted / red everywhere = the model drew its own layout: do not trust its labels there (Claude fixes the grid; add a lesson for next time)."""
        png, info = await call(ctx, lambda: get_service().grid_reference_diff(template_id))
        return [_image(png), TextContent(type="text", text=json.dumps(info, ensure_ascii=False))]

    @server.tool(annotations=READ)
    async def print_review(ctx: Context, template_id: str, piece: str | None = None, box: list[float] | None = None,
                           design: str | None = None, defects: bool = True, scale: float | None = None,
                           version: str | None = "draft") -> list[Image | TextContent]:
        """Review what actually prints, close up: the mockup rendered with the template's numbered squares (or
        `design`, an image source such as print-design:<id>), cut to `box` [x0, y0, x1, y1] photo px, else `piece`'s
        box, else the whole garment; rulers in photo px; `scale` zoom (default fits ~1100 px). With `defects` the print
        problems of every piece are tinted (magenta flip, red tear, blue squeezed, yellow stretched) and grouped into
        numbered red boxes, worst first (`spots`: n, piece, box, px per kind) - zoom into one with box. Look for what
        the numbers miss too: a square repeated or out of order, numbers turned, a seam where the squares break."""
        def go():
            return get_service().print_review(template_id, piece, box, design, defects, scale, version)
        png, info = await call(ctx, go)
        return [_image(png), TextContent(type="text", text=json.dumps(info, ensure_ascii=False))]

    @server.tool(annotations=READ)
    async def scores(ctx: Context, template_id: str, step: str = "all") -> dict:
        """The build steps' scores 0..100 (pass 95) and what still fails: step white | split | reference | fit (each
        piece; the step = its worst piece) | all."""
        def go():
            svc = get_service()
            steps = ("white", "split", "reference", "fit") if step == "all" else (step,)
            return {s: svc.step_score(template_id, s) for s in steps}
        return await call(ctx, go)

    @server.tool(annotations=WRITE)
    async def grid_reset(ctx: Context, template_id: str, piece: str) -> dict:
        """Drop a piece's saved step-3 grid: the render goes back to the machine's fit (sleeves: the harmonic fit,
        which folds nowhere), then publish. Compare with `grid_check` / `print_review` before and after."""
        return await call(ctx, lambda: get_service().grid_reset(template_id, piece))

    @server.tool(annotations=WRITE)
    async def cap_pose(ctx: Context, template_id: str, action: str = "get", values: dict | None = None,
                       add: dict | None = None, keep: list[str] | None = None) -> dict:
        """A cap's crown and brim print through a solid with a few numbers (capmodel), not a mesh fitted point by
        point: the crown half an ellipsoid (a, c), the brim a bent sheet (tilt, bend), turned by yaw / pitch / roll,
        seen in perspective (persp), laid on the photo (scale, tx, ty). action "get" (the pose, what each number
        does), "fit" (from the crown / brim masks, ~30 s; `keep` holds some numbers), "set" (`values` absolute,
        `add` relative, e.g. {"yaw": 5}), "undo". Each change publishes: look with mockup_render / print_review."""
        def go():
            svc = get_service()
            if action == "get":
                return svc.cap_pose(template_id)
            if action == "fit":
                return svc.cap_pose_fit(template_id, keep)
            if action == "set":
                return svc.cap_pose_set(template_id, values, add)
            if action == "undo":
                return svc.cap_pose_set(template_id, undo=True)
            raise ValueError("action: get | fit | set | undo")
        return await call(ctx, go)

    @server.tool(annotations=WRITE)
    async def sleeve_view(ctx: Context, template_id: str, piece: str, turn: str | float | None = None,
                          span: list[float] | None = None) -> dict:
        """How a sleeve (L / R) is turned in the photo - which half of the flat sleeve the camera sees (its centre
        line is the arm's outer line): turn "front" (default; 0), "3/4" (0.5), "side" (1: the outer side faces the
        camera, the middle half shows), "back" (2), any number between; or span [lo, hi] across the flat piece.
        Drops the sleeve's and its cuff's grids: run grid_auto on them again."""
        return await call(ctx, lambda: get_service().sleeve_view(template_id, piece, turn, span))

    @server.tool(annotations=WRITE)
    async def grid_reference_lesson(ctx: Context, add: str | None = None, remove: int | None = None) -> dict:
        """The lessons every reference prompt carries (all templates): add one when a picture made a mistake a
        general rule would prevent (short, an instruction to the image model, no photo-specific places); remove one
        (index) that turned out wrong. No argument: the list."""
        return await call(ctx, lambda: {"lessons": get_service().ref_lessons(add, remove)})

    @server.tool(annotations=WRITE)
    async def prompt_rules(ctx: Context, part: str | None = None, add: str | None = None, note: str | None = None,
                           update: str | None = None, text: str | None = None, on: bool | None = None,
                           remove: str | None = None) -> dict:
        """The prompt-rules page (app #/rules): what earlier pictures got wrong, one row each, appended to the image
        model's prompt of its part - white (step 1), split (step 2's panel map), reference (step 3's numbered
        picture), seamlines. After checking a picture, add a row for every mistake a general rule would prevent
        (`part`, `add` = a short instruction to the image model, `note` = what went wrong, on which template).
        `update` a row by id (`text`, `on`, `note`), `remove` one by id. No argument: every row."""
        def go():
            svc = get_service()
            if add:
                svc.prompt_rule_add({"part": part, "text": add, "note": note or "", "source": "agent"})
            if update:
                patch = {k: v for k, v in (("text", text), ("on", on), ("note", note)) if v is not None}
                svc.prompt_rule_update(update, patch)
            if remove:
                svc.prompt_rule_remove(remove)
            rows = svc.prompt_rules()["rows"]
            return {"rows": [r for r in rows if not part or r.get("part") == part]}
        return await call(ctx, go)

    @server.tool(annotations=WRITE)
    async def agent_feedback(ctx: Context, kind: str | None = None, text: str | None = None,
                             template_id: str | None = None, piece: str | None = None, where: list | None = None,
                             evidence: str | None = None, status: str | None = "open") -> dict:
        """Tell the people who build these tools what you were missing - the way to report it, instead of ending
        with "do you want me to change the code?". Add a row (`kind`, `text`) whenever:
        tool    you needed to see / measure / edit something no tool shows or does (say which call and what for);
        check   a check flags what you verified is right, or passes what is wrong (the two positions, the scale);
        harness labels_apply / the harness undid or spoiled your edit (where, before / after);
        grid    the machine's lattice is wrong in a way no grid_edit op fixes (pose, piece, numbers);
        prompt  Codex keeps drawing a mistake the prompt rules already forbid (which rule, how many times);
        skill   the skill / rules.md was unclear, wrong or missing a step.
        `text` = what is missing and what would help; `evidence` = numbers / coordinates; `where` = a box. The same
        wish already open is counted as a vote, not a new row. No `text`: the rows (`status` open | done | wontfix |
        all, `kind` to filter), most voted first, the 30 most voted, each cut short (`total` = how many) - read them
        first: a wish marked done tells you the tool now exists; `kind` narrows it to yours."""
        def go():
            svc = get_service()
            if text:
                return svc.feedback_add({"kind": kind, "text": text, "template": template_id or "", "piece": piece or "",
                                         "where": where, "evidence": evidence or "", "source": "agent"})
            return svc.feedback_list(None if status == "all" else status, kind, brief=True)
        return await call(ctx, go)

    @server.tool(annotations=READ)
    async def grid_reference_brief(ctx: Context, template_id: str) -> list[Image | TextContent]:
        """Step A of the reference: what the image model will get - image 1 the white garment photo, image 2 the cut
        numbered template - and the prompt (`base_prompt` = the general rules, `notes` = this photo's part, `prompt`
        = both). Read the photo (each arm's pose, where its outer line runs, what is hidden) and write the notes."""
        white, cut, info = await call(ctx, lambda: get_service().grid_reference_brief(template_id))
        return [_image(white, 90), _image(cut, 90), TextContent(type="text", text=json.dumps(info, ensure_ascii=False))]

    @server.tool(annotations=READ)
    async def grid_reference_view(ctx: Context, template_id: str, piece: str, box: list[float] | None = None,
                                  scale: float | None = None) -> list[Image | TextContent]:
        """One piece: [REFERENCE | NOW] side by side over a photo box (default the piece's; give a smaller box
        [x0, y0, x1, y1] to zoom), rulers in photo px. NOW = the numbered squares through the current grid, red dots
        at its labels' square centres. `labels` lists the piece's labels with `now` photo px. Read on the REFERENCE
        where each label's square centre is (photo px from the ruler) and give them to `grid_labels`."""
        def go():
            return get_service().grid_reference_view(template_id, piece, box, scale)
        png, info = await call(ctx, go)
        return [_image(png, 92), TextContent(type="text", text=json.dumps(info, ensure_ascii=False))]

    @server.tool(annotations=WRITE)
    async def grid_labels(ctx: Context, template_id: str, piece: str, labels: list[dict],
                          dense: bool = True, local: bool = True, mode: str | None = None,
                          keep_trend: bool = False) -> list[Image | TextContent]:
        """Bend one piece's grid through the labels you read on the reference: labels [{label: "F54", x, y}] = photo
        px of that square's centre on the REFERENCE (only labels you can read clearly; a repeated or wrong number:
        leave it out). The code knows each label's place on the template; moves are averaged smoothly, a label that
        disagrees with its neighbours by > 25 px is dropped. dense: 48 x 48 lattice (bands 48 x 6). local (default):
        only the bending at a fold's scale is taken - the smooth trend is left out (`trend_left_out_px`), each bend
        is capped at 15 px and fades to 0 at the piece's visible edge, because the image model does not keep the
        template's geometry; the seams keep the grid's place. Needs >= 6 labels. Saved (undo:
        grid_undo) and checked: returns used / dropped labels (left_px = still off after the fit) + grid_check.
        mode="pinned": take the whole move inside (match the reference's look) but none at the piece's edge (the
        seams stay); "free": the whole move, edges too; "local": as local=True.
        mode="bend" (best for F, B, L, R): no lattice is saved; the machine fit itself is bent through the labels
        (the reference's overall shift / squeeze / tilt left out, only the rows' bending taken; none at the seams,
        free along an arm covering the piece; eased where it would fold). Skip labels of squares a seam cuts (the
        shoulder row, the edge columns, the row at the hem): their text is not at the square's centre. Skip a
        piece whose numbers on the reference are wrong (repeated / out of order).
        keep_trend=true (mode=bend): also take the reference's overall shift / squeeze, when its rows sit where the
        photo's do and the machine's are off - a hoodie front: the reference hides the neckline inside the hood, the
        machine pins it on the hood's edge (rows ~30 px low, the neck drawn out: grid_check hood_neck). A front's edge
        along the hood is never held as a seam. Returns used / unknown labels."""
        def go():
            svc = get_service()
            info = svc.grid_labels(template_id, piece, labels, dense, local, mode, keep_trend)
            return info, svc.grid_view(template_id, piece)
        info, (png, view) = await call(ctx, go)
        return [_image(png), TextContent(type="text", text=json.dumps({**info, "view": view}, ensure_ascii=False))]

    @server.tool()
    async def grid_reference_skip(ctx: Context, template_id: str, piece: str, reason: str) -> dict:
        """The reference step's decision for a piece (F / B / L / R) when its labels are NOT used: why (Codex drew its
        squares wrong - which, the bend made the print worse - by how much, ...). Every fit piece needs a decision -
        grid_labels mode=bend or this - or `scores` step=reference fails. Drops a bend kept for the piece."""
        return await call(ctx, lambda: get_service().grid_reference_skip(template_id, piece, reason))

    @server.tool(annotations=READ)
    async def jobs_wait(ctx: Context, job_id: str, timeout_s: float = 30) -> dict:
        """Wait up to `timeout_s` s (max 75: a longer call is cut off by the client) for a job; returns it (status
        queued / running / done / failed, result files, error, ms). Still running: call it again."""
        return await call(ctx, lambda: get_service().wait(job_id, _w(timeout_s)))
