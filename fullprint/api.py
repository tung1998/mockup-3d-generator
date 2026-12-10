"""The AOP REST routes, over `service.Service` (see docs/README.md for the bodies):

templates  POST /templates, GET /templates, GET|PATCH /templates/{id}, GET /templates/{id}/image
step 1     POST /templates/{id}/segment, POST /templates/{id}/pieces, PATCH|DELETE /templates/{id}/pieces/{pid},
           POST /templates/{id}/shading
step 2     POST /templates/{id}/pieces/{pid}/mesh, PUT /templates/{id}/pieces/{pid}/pins,
           PUT /templates/{id}/pieces/{pid}/placement, POST|DELETE /templates/{id}/seams,
           GET /templates/{id}/locate?x=&y=
step 3     PUT|DELETE /templates/{id}/pieces/{pid}/blocks/{size}, POST /templates/{id}/publish
render     GET /templates/{id}/preview?overlay=checker|grid|masks|garment|shading|checker+grid, POST /render,
           GET|PUT /templates/{id}/labels (the pixel panel map), POST /print-files, GET /jobs/{id}, GET /jobs/{id}/files/{name}, POST /batch
print tpl  GET /print-templates, GET /print-templates/{kind}, GET /print-templates/{kind}/files/{name},
           GET|PUT /settings (the setup page: image provider, agent runner, API keys as `secrets`) + POST /settings/test/{name} + GET /settings/status; POST|GET /templates/{id}/agent; GET|POST|DELETE /templates/{id}/chat (+ /stop: the detail page's chat)
POST /templates/{id}/steps/white|split (one build step, a job) + GET .../steps/white|split/check (?view=1: a picture)
GET /templates/{id}/print-grid/{piece}/check (?view=1) + POST .../auto | edit {ops} | undo (step 3, one piece)
GET /templates/{id}/print-review ?piece= &box=x0,y0,x1,y1 &design= &defects=0 &info=1 (the numbered squares
    rendered, print defects tinted and numbered)
GET|POST /templates/{id}/cap-pose (a cap's model pose: {fit, keep} | {values, add} | {undo})
GET|PUT /templates/{id}/print-grid/{piece} (step 3's fit grid: template lattice nodes on the photo)
           GET /templates/{id}/print-template?kind= (its print template + each piece's box on it)
designs    GET /print-designs?kind=, POST /print-designs {kind, name, image} | {kind, name, pieces: {slot: image},
           replaces?}, DELETE /print-designs/{id}, GET /print-templates/{kind}/design-slots,
           GET /print-designs/{id}/pieces/{slot},
           GET /print-designs/{id}/image?small=1 (the design library: whole-canvas images, used as print-design:<id>)

A refusal is `{"error": message}` with its status (404 unknown, 409 exists, 422 a bad field)."""
from pathlib import Path
from typing import Callable

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from fullprint.service import AopError, Service


def make_router(get_service: Callable[[Request], Service], prefix: str = "", dependencies=None) -> APIRouter:
    router = APIRouter(prefix=prefix, dependencies=dependencies or [])

    async def body(request: Request, kind=dict):
        try:
            data = await request.json()
        except ValueError:
            raise AopError("the body must be JSON")
        if not isinstance(data, kind):
            raise AopError(f"the body must be a JSON {'object' if kind is dict else 'list'}")
        return data

    async def opt_body(request: Request) -> dict:
        """A JSON object body, or {} when there is none."""
        return await body(request) if (await request.body()).strip() else {}

    async def call(fn, *args):
        try:
            return await run_in_threadpool(fn, *args)
        except AopError as exc:
            return JSONResponse({"error": exc.message}, status_code=exc.status)

    def png(data: bytes, headers: dict | None = None) -> Response:
        return Response(data, media_type="image/png", headers=headers or {})

    def route(method: str, path: str):
        """An async handler whose refusals (bad JSON too) become the error body."""
        def deco(fn):
            async def handler(request: Request):
                try:
                    return await fn(request, **request.path_params)
                except AopError as exc:
                    return JSONResponse({"error": exc.message}, status_code=exc.status)
            handler.__name__ = fn.__name__
            router.add_api_route(path, handler, methods=[method])
            return fn
        return deco

    svc = get_service

    # --- templates ----------------------------------------------------------------------------------------------------------
    @route("POST", "/templates")
    async def create_template(request):
        return await call(svc(request).create_template, await body(request))

    @route("GET", "/templates")
    async def list_templates(request):
        return await call(svc(request).list_templates)

    @route("GET", "/templates/{template_id}")
    async def get_template(request, template_id):
        return await call(svc(request).template, template_id, request.query_params.get("version", "draft"))

    @route("PATCH", "/templates/{template_id}")
    async def patch_template(request, template_id):
        return await call(svc(request).update_template, template_id, await body(request))

    @route("GET", "/templates/{template_id}/image")
    async def image(request, template_id):
        size = request.query_params.get("max", "")
        if size.isdigit():  # a thumbnail (the list of runs)
            result = await call(svc(request).thumbnail, template_id, min(max(int(size), 32), 1024))
            return Response(result, media_type="image/jpeg") if isinstance(result, bytes) else result

        def go():
            d = svc(request)._dir(template_id)
            return d / "image.png"
        result = await call(go)
        return FileResponse(result, media_type="image/png") if not isinstance(result, Response) else result

    # --- step 1 -------------------------------------------------------------------------------------------------------------
    @route("POST", "/templates/{template_id}/segment")
    async def segment(request, template_id):
        b = await body(request)
        return await call(svc(request).segment, template_id, b.get("rect"), b.get("include"), b.get("exclude"),
                          b.get("excludeSkin", True))

    @route("POST", "/templates/{template_id}/pieces")
    async def add_piece(request, template_id):
        return await call(svc(request).add_piece, template_id, await body(request))

    @route("PATCH", "/templates/{template_id}/pieces/{piece}")
    async def update_piece(request, template_id, piece):
        return await call(svc(request).update_piece, template_id, piece, await body(request))

    @route("DELETE", "/templates/{template_id}/pieces/{piece}")
    async def delete_piece(request, template_id, piece):
        return await call(svc(request).delete_piece, template_id, piece)

    @route("POST", "/templates/{template_id}/shading")
    async def shading(request, template_id):
        b = await body(request)
        return await call(svc(request).extract_shading, template_id, float(b.get("strength", 1.0)),
                          float(b.get("basePercentile", 99.0)))

    # --- step 2 -------------------------------------------------------------------------------------------------------------
    @route("POST", "/templates/{template_id}/pieces/{piece}/mesh")
    async def mesh(request, template_id, piece):
        b = await body(request)
        return await call(svc(request).build_mesh, template_id, piece, float(b.get("density", 24)))

    @route("PUT", "/templates/{template_id}/pieces/{piece}/pins")
    async def pins(request, template_id, piece):
        try:
            b = await request.json()
        except ValueError:
            raise AopError("the body must be JSON")
        pins_ = b if isinstance(b, list) else (b or {}).get("pins", [])
        anchor = None if isinstance(b, list) else b.get("anchorOutline")
        return await call(svc(request).set_pins, template_id, piece, pins_, anchor)

    @route("PUT", "/templates/{template_id}/pieces/{piece}/placement")
    async def placement(request, template_id, piece):
        return await call(svc(request).set_placement, template_id, piece, await body(request))

    @route("POST", "/templates/{template_id}/seams")
    async def link(request, template_id):
        b = await body(request)
        if not b.get("a") or not b.get("b"):
            raise AopError("a and b (the two pieces) are required")
        return await call(svc(request).link_seam, template_id, b["a"], b["b"], b.get("tol"), b.get("between"))

    @route("DELETE", "/templates/{template_id}/seams")
    async def unlink(request, template_id):
        q = request.query_params
        return await call(svc(request).unlink_seam, template_id, q.get("a", ""), q.get("b", ""))

    @route("GET", "/templates/{template_id}/locate")
    async def locate(request, template_id):
        try:
            x, y = float(request.query_params["x"]), float(request.query_params["y"])
        except (KeyError, ValueError):
            raise AopError("x and y (photo px) are required")
        return await call(svc(request).locate, template_id, x, y)

    # --- step 3 -------------------------------------------------------------------------------------------------------------
    @route("PUT", "/templates/{template_id}/pieces/{piece}/blocks/{size}")
    async def put_block(request, template_id, piece, size):
        return await call(svc(request).put_block, template_id, piece, size, await body(request))

    @route("DELETE", "/templates/{template_id}/pieces/{piece}/blocks/{size}")
    async def delete_block(request, template_id, piece, size):
        return await call(svc(request).delete_block, template_id, piece, size)

    @route("POST", "/templates/{template_id}/auto")
    async def auto(request, template_id):
        try:
            b = await request.json()
        except ValueError:
            b = {}
        b = b or {}
        return await call(lambda: svc(request).auto_job(template_id, str(b.get("provider", "codex")),
                                                        int(b.get("reviewRounds", 0)), bool(b.get("publish", True)),
                                                        method=str(b.get("method", "paint")),
                                                        whiten=bool(b.get("whiten", True))))

    @route("GET", "/templates/{template_id}/files/{name}")
    async def step_file(request, template_id, name):
        """The pictures of the build's steps: original (as uploaded), white (step 1), paint (the AI's map), and the
        light as 2D-mockup layers: shadow (black, alpha = how dark: put it over the design in Multiply / Normal) and
        highlight (white, alpha = how bright: Screen / Normal), transparent off the garment; garment: the garment cut
        out of the photo (the layer the pieces are split from)."""
        if name in ("shadow", "highlight", "garment"):
            result = await call(svc(request).light_layer, template_id, name)
            if isinstance(result, Response):
                return result
            return Response(result, media_type="image/png", headers={
                "Content-Disposition": f'inline; filename="{template_id}-{name}.png"'})
        if name == "grid_ref_template":  # the reference job's input: made on the first look
            await call(svc(request).grid_reference_input, template_id)
        if name not in ("original", "white", "paint", "grid_ref", "grid_ref_template"):
            raise AopError("file not found", 404)

        def go():
            f = svc(request)._dir(template_id) / f"{name}.png"
            if not f.is_file():
                raise AopError("file not found", 404)
            return f
        result = await call(go)
        if isinstance(result, Response):
            return result
        size = request.query_params.get("max", "")
        if size.isdigit():
            def small():
                from PIL import Image
                import io
                im = Image.open(result).convert("RGB")
                im.thumbnail((int(size), int(size)))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=85)
                return buf.getvalue()
            return Response(await run_in_threadpool(small), media_type="image/jpeg")
        return FileResponse(result, media_type="image/png")

    @route("GET", "/templates/{template_id}/labels")
    async def get_labels(request, template_id):
        """The panel map, one exact palette colour per pixel (black = not garment): what the pixel editor paints.
        ?legend=1 answers the palette instead."""
        if request.query_params.get("legend"):
            return await call(svc(request).labels_legend)
        result = await call(svc(request).labels_png, template_id)
        return result if isinstance(result, Response) else png(result, {"Cache-Control": "no-store"})

    @route("PUT", "/templates/{template_id}/labels")
    async def put_labels(request, template_id):
        """{image: data URL of the painted map, publish?}: pieces, meshes, seams, light rebuilt from it (no AI)."""
        return await call(svc(request).put_labels, template_id, await body(request))

    @route("GET", "/templates/{template_id}/marks")
    async def marks_list(request, template_id):
        return await call(lambda: svc(request).marks(template_id))

    @route("POST", "/templates/{template_id}/marks")
    async def marks_add(request, template_id):
        b = await body(request)
        return await call(lambda: svc(request).mark_add(template_id, b.get("box"), b.get("note", "")))

    @route("POST", "/templates/{template_id}/marks/{mark_id}")
    async def marks_update(request, template_id, mark_id):
        b = await body(request)
        return await call(lambda: svc(request).mark_update(template_id, mark_id, b.get("done"), b.get("reply"),
                                                           bool(b.get("delete", False))))

    @route("POST", "/templates/{template_id}/pixels/view")
    async def pixels_view(request, template_id):
        """{box?, scale?, base?, fill?, outline?, grid?, marks?, defects?, seams?}: a zoomed PNG of the panel map (X-View-Info: JSON)."""
        b = await body(request)
        result = await call(lambda: svc(request).pixel_view(template_id, b.get("box"), b.get("scale"),
                                                            b.get("base", "photo"), b.get("fill", 0.0),
                                                            b.get("outline", True), b.get("grid"), b.get("marks"),
                                                            bool(b.get("defects", False)),
                                                            bool(b.get("seams", False))))
        if isinstance(result, Response):
            return result
        data, info = result
        import json as _json
        return png(data, {"X-View-Info": _json.dumps(info, ensure_ascii=True)})

    @route("POST", "/templates/{template_id}/pixels/info")
    async def pixels_info(request, template_id):
        b = await body(request)
        return await call(lambda: {"points": svc(request).pixel_info(template_id, b.get("points"))})

    @route("GET", "/templates/{template_id}/pixels/issues")
    async def pixels_issues(request, template_id):
        k = int(request.query_params.get("k", 12))
        result = await call(svc(request).pixel_issues, template_id, k)
        return result if isinstance(result, Response) else {"issues": result[0]}

    @route("POST", "/templates/{template_id}/labels/edit")
    async def labels_edit(request, template_id):
        b = await body(request)
        return await call(svc(request).labels_edit, template_id, b.get("ops"), b.get("note", ""))

    @route("POST", "/templates/{template_id}/labels/refine")
    async def labels_refine(request, template_id):
        b = await body(request)
        return await call(lambda: svc(request).labels_refine(template_id, b.get("box"), b.get("method", "snap"),
                                                             b.get("piece"), b.get("radii"), int(b.get("band", 6)),
                                                             other=b.get("other"), grow=bool(b.get("grow", False)),
                                                             use_lines=bool(b.get("use_lines", True))))

    @route("POST", "/templates/{template_id}/seam-lines")
    async def seam_lines(request, template_id):
        b = await body(request)
        return await call(lambda: svc(request).seam_lines_job(template_id, b.get("provider", "codex"),
                                                              fresh=bool(b.get("fresh", False))))

    @route("POST", "/templates/{template_id}/labels/drag")
    async def labels_drag(request, template_id):
        b = await body(request)
        return await call(lambda: svc(request).labels_drag(template_id, b.get("piece", ""), b.get("drags"),
                                                           float(b.get("radius", 20)), b.get("only"), b.get("note", "")))

    @route("GET", "/templates/{template_id}/seam-graph")
    async def seam_graph(request, template_id):
        q = request.query_params
        box = [float(v) for v in q["box"].split(",")] if q.get("box") else None
        image = q.get("format", "json") == "png"
        result = await call(lambda: svc(request).seam_graph(template_id, q.get("level", 1), box,
                                                            float(q["scale"]) if q.get("scale") else None,
                                                            q.get("base", "white"), image=image))
        if isinstance(result, Response):
            return result
        return png(result[0], {"Cache-Control": "no-store"}) if image else result[1]

    @route("POST", "/templates/{template_id}/seam-graph")
    async def seam_graph_edit(request, template_id):
        b = await body(request)
        return await call(lambda: svc(request).seam_graph_edit(template_id, b.get("ops"), b.get("level", 1),
                                                               b.get("version"), b.get("note", "")))

    @route("POST", "/templates/{template_id}/labels/undo")
    async def labels_undo(request, template_id):
        return await call(svc(request).labels_undo, template_id)

    @route("POST", "/templates/{template_id}/labels/apply")
    async def labels_apply(request, template_id):
        b = await body(request)
        return await call(svc(request).labels_apply, template_id, bool(b.get("publish", True)))

    @route("GET", "/templates/{template_id}/layers")
    async def layers(request, template_id):
        """The piece layers of the last automatic build: one RGBA cut-out of the photo per panel + an overlay."""
        def go():
            d = svc(request)._dir(template_id) / "layers"
            return sorted(f.stem for f in d.glob("*.png")) if d.is_dir() else []
        return await call(go)

    @route("GET", "/templates/{template_id}/layers/{name}")
    async def layer_file(request, template_id, name):
        def go():
            d = (svc(request)._dir(template_id) / "layers").resolve()
            f = (d / f"{name}.png").resolve()
            if not f.is_relative_to(d) or not f.is_file():
                raise AopError("layer not found", 404)
            return f
        result = await call(go)
        if isinstance(result, Response):
            return result
        if request.query_params.get("src") == "ref":  # the reference picture (numbered squares) cut to the piece
            def ref():
                from PIL import Image
                import io
                lay = Image.open(result).convert("RGBA")
                f = svc(request)._dir(template_id) / "grid_ref.png"
                if not f.is_file():
                    raise AopError("no reference picture", 404)
                im = Image.open(f).convert("RGB").resize(lay.size, Image.LANCZOS).convert("RGBA")
                im.putalpha(lay.getchannel("A"))
                buf = io.BytesIO()
                im.save(buf, "PNG")
                return Response(buf.getvalue(), media_type="image/png")
            return await call(ref)
        if request.query_params.get("crop"):  # only the panel's box (a thumbnail); the full frame stacks in an editor
            def crop():
                from PIL import Image
                import io
                im = Image.open(result)
                box = im.getchannel("A").getbbox() if im.mode == "RGBA" else None
                if box:
                    im = im.crop(box)
                im.thumbnail((400, 400))
                buf = io.BytesIO()
                im.save(buf, "PNG")
                return buf.getvalue()
            return Response(await run_in_threadpool(crop), media_type="image/png")
        return FileResponse(result, media_type="image/png")

    @route("POST", "/templates/{template_id}/publish")
    async def publish(request, template_id):
        try:
            b = await request.json()
        except ValueError:
            b = {}
        return await call(svc(request).publish, template_id, str((b or {}).get("note", "")))

    # --- print templates --------------------------------------------------------------------------------------------------
    @route("GET", "/print-templates")
    async def print_templates(request):
        return await call(svc(request).print_templates)

    @route("GET", "/print-templates/{kind}")
    async def print_template(request, kind):
        return await call(svc(request).print_template, kind)

    @route("GET", "/print-templates/{kind}/files/{name}")
    async def print_template_file(request, kind, name):
        result = await call(svc(request).print_template_file, kind, name)
        if isinstance(result, Response):
            return result
        media = "image/jpeg" if result.suffix == ".jpg" else "image/png"
        return FileResponse(result, media_type=media, headers={"Cache-Control": "max-age=3600"})

    @route("GET", "/print-designs")
    async def print_designs(request):
        return await call(svc(request).print_designs, request.query_params.get("kind") or None)

    @route("POST", "/print-designs")
    async def add_print_design(request):
        return await call(svc(request).add_print_design, await body(request))

    @route("GET", "/print-templates/{kind}/design-slots")
    async def print_design_slots(request, kind):
        return await call(svc(request).print_design_slots, kind)

    @route("GET", "/print-designs/{design_id}/pieces/{slot}")
    async def print_design_piece(request, design_id, slot):
        result = await call(svc(request).print_design_piece, design_id, slot)
        return result if isinstance(result, Response) else FileResponse(result, media_type="image/jpeg")

    @route("DELETE", "/print-designs/{design_id}")
    async def delete_print_design(request, design_id):
        return await call(svc(request).delete_print_design, design_id)

    @route("GET", "/print-designs/{design_id}/image")
    async def print_design_image(request, design_id):
        result = await call(svc(request).print_design_file, design_id, bool(request.query_params.get("small")))
        return result if isinstance(result, Response) else FileResponse(result, media_type="image/jpeg")

    @route("GET", "/templates/{template_id}/print-template")
    async def template_print(request, template_id):
        return await call(svc(request).template_print, template_id, request.query_params.get("kind") or None)

    @route("GET", "/templates/{template_id}/print-grid/{piece}")
    async def print_grid(request, template_id, piece):
        q = request.query_params
        num = lambda k: int(q[k]) if q.get(k, "").isdigit() else None  # noqa: E731
        return await call(svc(request).print_grid, template_id, piece, num("cols"), num("rows"))

    @route("PUT", "/templates/{template_id}/print-grid/{piece}")
    async def set_print_grid(request, template_id, piece):
        return await call(svc(request).set_print_grid, template_id, piece, await body(request))

    # --- the prompt-rules page: what earlier pictures got wrong, one row each (prompt_rules.py) ----------------------
    @route("GET", "/prompt-rules")
    async def get_prompt_rules(request):
        return await call(svc(request).prompt_rules)

    @route("POST", "/prompt-rules")
    async def add_prompt_rule(request):
        return await call(svc(request).prompt_rule_add, await body(request))

    @route("PUT", "/prompt-rules/{rid}")
    async def put_prompt_rule(request, rid):
        return await call(svc(request).prompt_rule_update, rid, await body(request))

    @route("DELETE", "/prompt-rules/{rid}")
    async def del_prompt_rule(request, rid):
        return await call(svc(request).prompt_rule_remove, rid)

    # --- what the agents found missing: tools, checks, harness steps, rules (feedback.py) ----------------------------
    @route("GET", "/agent-feedback")
    async def get_agent_feedback(request):
        q = request.query_params
        return await call(svc(request).feedback_list, q.get("status", "open"), q.get("kind"))

    @route("POST", "/agent-feedback")
    async def add_agent_feedback(request):
        return await call(svc(request).feedback_add, await body(request))

    @route("PUT", "/agent-feedback/{rid}")
    async def put_agent_feedback(request, rid):
        return await call(svc(request).feedback_update, rid, await body(request))

    # --- setup (who does what) and the agent run --------------------------------------------------------------------------
    @route("GET", "/settings")
    async def get_settings(request):
        return await call(svc(request).settings)

    @route("PUT", "/settings")
    async def put_settings(request):
        return await call(svc(request).set_settings, await body(request))

    @route("GET", "/settings/status")
    async def settings_status(request):
        return await call(svc(request).settings_status)

    @route("POST", "/settings/test/{name}")
    async def settings_test(request, name):
        return await call(svc(request).settings_test, name)

    @route("GET", "/settings/image-models/{provider}")
    async def settings_image_models(request, provider):
        from fullprint.ai import models
        return await call(models.image_models, provider)

    @route("GET", "/templates/{template_id}/chat")
    async def chat_get(request, template_id):
        return await call(svc(request).chat, template_id)

    @route("POST", "/templates/{template_id}/chat")
    async def chat_send(request, template_id):
        return await call(svc(request).chat_send, template_id, await body(request))

    @route("POST", "/templates/{template_id}/chat/stop")
    async def chat_stop(request, template_id):
        return await call(svc(request).chat_stop, template_id)

    @route("DELETE", "/templates/{template_id}/chat")
    async def chat_clear(request, template_id):
        return await call(svc(request).chat_clear, template_id)

    @route("POST", "/templates/{template_id}/agent")
    async def agent_run(request, template_id):
        b = await opt_body(request)
        return await call(svc(request).agent_job, template_id, b.get("steps"), b.get("pieces"))

    @route("GET", "/templates/{template_id}/agent")
    async def agent_state(request, template_id):
        return await call(svc(request).agent_state, template_id)

    # --- the three build steps one at a time, each checked (fullprint/checks.py) ----------------------------------------
    @route("POST", "/templates/{template_id}/steps/white")
    async def step_white(request, template_id):
        b = await opt_body(request)
        return await call(svc(request).step_white_job, template_id, b.get("provider") or None, bool(b.get("fresh")))

    @route("POST", "/templates/{template_id}/steps/split")
    async def step_split(request, template_id):
        b = await opt_body(request)
        return await call(svc(request).step_split_job, template_id, b.get("provider") or None,
                          bool(b.get("publish", True)), bool(b.get("fresh")), bool(b.get("reuse_paint")))

    @route("GET", "/templates/{template_id}/steps/white/check")
    async def step_white_check(request, template_id):
        if request.query_params.get("view"):
            result = await call(svc(request).white_view, template_id)
            return result if isinstance(result, Response) else Response(result, media_type="image/png")
        return await call(svc(request).white_check, template_id)

    @route("GET", "/templates/{template_id}/steps/split/check")
    async def step_split_check(request, template_id):
        return await call(svc(request).split_check, template_id, int(request.query_params.get("k", 12)))

    @route("GET", "/templates/{template_id}/print-grid/{piece}/check")
    async def grid_check(request, template_id, piece):
        if request.query_params.get("view"):
            result = await call(svc(request).grid_view, template_id, piece)
            return result if isinstance(result, Response) else Response(result[0], media_type="image/png")
        return await call(svc(request).grid_check, template_id, piece)

    @route("POST", "/templates/{template_id}/print-grid/{piece}/auto")
    async def grid_auto(request, template_id, piece):
        b = await opt_body(request)
        return await call(svc(request).grid_auto, template_id, piece, b.get("cols"), b.get("rows"),
                          None if b.get("snap") is None else bool(b["snap"]))

    @route("POST", "/templates/{template_id}/print-grid/{piece}/edit")
    async def grid_edit(request, template_id, piece):
        b = await body(request)
        return await call(svc(request).grid_edit, template_id, piece, b.get("ops"))

    @route("POST", "/templates/{template_id}/print-grid/{piece}/undo")
    async def grid_undo(request, template_id, piece):
        return await call(svc(request).grid_undo, template_id, piece)

    @route("GET", "/templates/{template_id}/cap-pose")
    async def get_cap_pose(request, template_id):
        return await call(svc(request).cap_pose, template_id)

    @route("POST", "/templates/{template_id}/cap-pose")
    async def set_cap_pose(request, template_id):
        b = await body(request)
        s = svc(request)
        if b.get("fit"):
            return await call(s.cap_pose_fit, template_id, b.get("keep"))
        return await call(s.cap_pose_set, template_id, b.get("values"), b.get("add"), bool(b.get("undo")))

    @route("GET", "/templates/{template_id}/print-review")
    async def print_review(request, template_id):
        q = request.query_params
        box = [float(v) for v in q["box"].split(",")] if q.get("box") else None
        result = await call(svc(request).print_review, template_id, q.get("piece") or None, box,
                            q.get("design") or None, q.get("defects", "1") != "0")
        if isinstance(result, Response):
            return result
        if q.get("info"):
            return result[1]
        return Response(result[0], media_type="image/png")

    @route("GET", "/templates/{template_id}/scores/{step}")
    async def step_score(request, template_id, step):
        return await call(svc(request).step_score, template_id, step)

    @route("GET", "/templates/{template_id}/grid-reference")
    async def grid_reference_input(request, template_id):
        return await call(svc(request).grid_reference_input, template_id)

    @route("POST", "/templates/{template_id}/grid-reference")
    async def grid_reference(request, template_id):
        b = await opt_body(request)
        return await call(svc(request).grid_reference_job, template_id, b.get("provider"), b.get("notes"),
                          b.get("mode") or "dress", bool(b.get("fresh")), b.get("view"))

    @route("GET", "/templates/{template_id}/grid-reference/diff")
    async def grid_reference_diff(request, template_id):
        png, info = await call(svc(request).grid_reference_diff, template_id)
        if request.query_params.get("info"):
            return info
        return Response(png, media_type="image/png")

    @route("GET", "/templates/{template_id}/print-grid/{piece}/reference")
    async def grid_reference_view(request, template_id, piece):
        q = request.query_params
        box = [float(v) for v in q["box"].split(",")] if q.get("box") else None
        result = await call(svc(request).grid_reference_view, template_id, piece, box,
                            float(q["scale"]) if q.get("scale") else None)
        if not isinstance(result, tuple):
            return result
        data, info = result
        return png(data) if q.get("view") else info

    @route("POST", "/templates/{template_id}/print-grid/{piece}/labels")
    async def grid_labels(request, template_id, piece):
        b = await body(request)
        return await call(svc(request).grid_labels, template_id, piece, b.get("labels"), b.get("dense", True),
                          b.get("local", True), b.get("mode"), bool(b.get("keep_trend", False)))

    # --- render -------------------------------------------------------------------------------------------------------------
    @route("GET", "/templates/{template_id}/preview")
    async def preview(request, template_id):
        q = request.query_params
        max_size = int(q["maxSize"]) if q.get("maxSize", "").isdigit() else None
        result = await call(svc(request).preview, template_id, q.get("overlay", "checker"), max_size,
                            q.get("version", "draft"))
        return png(result) if isinstance(result, bytes) else result

    @route("POST", "/render")
    async def render(request):
        b = await body(request)
        s = svc(request)
        if b.get("async"):
            return await call(s.render_job, b)
        result = await call(lambda: (s.render(b), s.render_version(b)))
        if not isinstance(result, tuple):
            return result
        (data, ms), version = result
        return png(data, {"X-Render-Ms": f"{ms:.1f}", "X-Template-Version": str(version)})

    @route("POST", "/print-files")
    async def print_files(request):
        b = await body(request)
        s = svc(request)
        job = await call(s.print_job, b)
        if isinstance(job, dict) and b.get("wait", 30):
            return await call(s.wait, job["id"], float(b.get("wait", 30)))
        return job

    @route("GET", "/jobs/{job_id}")
    async def job(request, job_id):
        wait = float(request.query_params.get("wait", 0) or 0)
        s = svc(request)
        return await call(s.wait, job_id, wait) if wait else await call(s.job, job_id)

    @route("GET", "/jobs/{job_id}/files/{name}")
    async def job_file(request, job_id, name):
        result = await call(svc(request).job_file, job_id, name)
        if isinstance(result, Response):
            return result
        media = "image/svg+xml" if result.suffix == ".svg" else "image/png"
        return FileResponse(result, media_type=media, filename=result.name)

    @route("POST", "/batch")
    async def batch(request):
        b = await body(request)
        return await call(svc(request).batch, b.get("calls"))

    return router


EDITOR = Path(__file__).parent / "static" / "editor.html"


SIMPLE = Path(__file__).parent / "static" / "app.html"
PIXELS = Path(__file__).parent / "static" / "pixels.html"


def editor_route(app, path: str) -> None:
    """The pages (no data in them: their API calls carry the token typed into them): the simple one at
    `<base>/app` (photo in, mockup / print files out, the list of runs) and the detailed editor at `path`. Sent with
    no-cache: the browser asks again each load (304 when unchanged), so an edited page or script shows at once."""
    fresh = {"Cache-Control": "no-cache"}
    @app.get(path, include_in_schema=False)
    async def editor():
        return FileResponse(EDITOR, media_type="text/html", headers=fresh)

    @app.get(path.rsplit("/", 1)[0] + "/app", include_in_schema=False)
    async def simple():
        return FileResponse(SIMPLE, media_type="text/html", headers=fresh)

    @app.get(path.rsplit("/", 1)[0] + "/pixels", include_in_schema=False)
    async def pixels():
        return FileResponse(PIXELS, media_type="text/html", headers=fresh)

    @app.get(path.rsplit("/", 1)[0] + "/static/warp.js", include_in_schema=False)
    async def warp_js():  # the warp grid of the app's design step
        return FileResponse(PIXELS.parent / "warp.js", media_type="text/javascript", headers=fresh)

    @app.get(path.rsplit("/", 1)[0] + "/static/fitgrid.js", include_in_schema=False)
    async def fitgrid_js():  # step 3's template fit grid
        return FileResponse(PIXELS.parent / "fitgrid.js", media_type="text/javascript", headers=fresh)
