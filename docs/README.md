# AOP mockups (all-over-print / cut-and-sew)

From one garment photo to mockups and print files, with no hand-written JSON. No AI call is involved (0đ).

1. **Pieces.** Segment the garment from the background (GrabCut; skin is not garment). Draw a rough outline of
   each piece (F / B / L / R / collar / cuff / hem ...); it snaps to the edges. Set `z`: higher is in front, so an
   arm crossing the body gets a higher z than F and hides it. Extract the shading as two maps: shadow (multiply)
   and highlight (screen). This works for any garment colour.
2. **Warp.** Each printable piece gets a triangle mesh fitted to its outline. Link neighbouring pieces at their
   seams: the seam vertices become one, identical after every solve. Pins `{src: piece uv, dst: photo px}` bend
   the design into the folds (as-rigid-as-possible, the outline kept in place). `placement` (rotate / scale /
   offset) sets each piece's pattern direction on the design; `grain` records the fabric grain.
3. **Output.** Publish freezes a locked version. Renders use the latest published version (or `version: "draft"`).
   Print files are jobs: a real pattern block (SVG / DXF upload, per size) with bleed and a cut-line SVG with
   notches; or, with no block for that size, the mesh outline (labelled fallback).

Code: `fullprint/`. Tests: `tests/test_aop.py` (phase 1) and `tests/test_aop_editing.py`.

## Automatic build (photo in, template out)

**Default method `paint` (since 2026-11-30)**: normalize (the image model makes the garment white) → paint (it
repaints the **white** photo as a flat-colour panel map) → layers → pieces → seams → light → publish. After step 1
the white photo is the template and the only truth (the person, 2026-12-03): the map is painted, fitted, checked and
fixed on it and the mockup renders on it; `original.png` only serves step 1's alignment check (the image model draws
the white garment 10-20 px wider at shoulders / sleeves, and that cloth belongs to the pieces). The outline is
GrabCut on the white photo in a ±24 px band around the map, smoothed (σ 2) and
grown 1 px; then every border (garment / wall, garment / hand, panel / panel) is snapped onto the photo's
edges (`layers.snap_labels`, a multi-label guided filter, 12 → 6 → 3 px). Variants are built (~2 s each, no AI) and the one `fullprint/quality.py` scores best is kept
(another must beat the plain one by 2 points). Light = the white photo's folds × the photo's own fine texture
(`source: mix`). Comparisons: `scripts/aop_experiments.py` (reuses saved AI outputs, 0 calls); the 2026-11-30 study
is in `jobs/aop/_experiments/REPORT.md` (mean score -10 → 62 on 5 photos). Weak spots: grey / white cloth on beige
skin or walls, painted nails over the garment, hair over it.

The older method `outline` follows:

Upload a photo with **AI builds it** ticked in the editor (or click **AI build this one**). You can also call
`POST /templates/{id}/auto {provider: codex|gemini|openai, reviewRounds: 0-3, publish}` or the MCP tool
`template_auto`. It is a job: `GET /jobs/{id}` shows `progress`. `fullprint/auto.py`:

1. **look**: the AI reads the photo once (with a coordinate grid). It returns the garment's box, a rough outline,
   code, printable and z for every visible piece, the things in front (arms, hands, hair, a necklace) and the seams.
2. **segment**: GrabCut seeded by those outlines: inside them is garment, far outside is background. Of the things
   in front, only real skin and thin detail (a chain) are cut out, not the whole shape the AI drew.
3. **pieces**: every garment pixel goes to the front-most AI outline holding it, else the nearest one. Each piece's
   outline is its region's contour, so the pieces tile the garment with no gap. Meshes are fitted.
4. **seams** are linked along the shared borders. **Light**: shading, a little displacement, and the scale
   (px per cm) from the front's width.
5. **review** (optional, 1 round by default): the AI compares the photo with the pieces and the checker. Below
   8/10 it returns corrected outlines, and the template is rebuilt.
6. **publish**. A person checks it in the editor and touches it up if needed (outline, z, pins), then publishes again.

Codex answers are cached by image + prompt. A trial on a grey tee in front of a busy curtain, with a necklace:
look 46 s + review 140 s (Codex), local steps about 6 s per build, review score 6, rebuilt once. Result:
4 pieces, 2 seams at 0 jump, the necklace kept in front, render about 0.23 s.

## Run

```bash
fullprint serve --port 8090 --root jobs/aop --read-root docs/samples
#   simple page: http://127.0.0.1:8090/app  (photo in -> AI builds it -> mockup / print files out; the list of runs)
#   web editor:  http://127.0.0.1:8090/editor?t=<id>  (touch-ups: outlines, z, pins, seams, blocks)
#   REST:        http://127.0.0.1:8090/...      MCP: http://127.0.0.1:8090/mcp
#   without a token only localhost; elsewhere --token <secret> (MOCKGEN_AOP_TOKEN) + Authorization: Bearer
claude mcp add --transport http fullprint http://127.0.0.1:8090/mcp
```

Files go under `--root` (default `MOCKGEN_AOP_DIR`, else `jobs/aop`).

## Editor flow (a non-developer)

1. **New from photo** (choose a file, optionally an id). Choose **segment box**, drag a box around the garment
   (leave the trousers out), then **Segment**. View `garment` to check the result.
2. **Draw piece**: click the outline points, choose the code, `z` and printable, keep *snap* on, then **Add drawn
   piece** (or double-click / Enter). View `masks` to see each piece's visible part and its z. **edit** on a row
   lets you drag its points, then **Save outline**.
3. **Seam ends**: click the seam's two ends, choose A / B, then **Link seam**. **Extract shading**.
4. **Pins**: on the checker view, press where the design should move and drag to where it belongs. The piece is
   solved at once (~0.2 s) and the preview refreshes. Pins are listed per piece and can be removed.
   **Clear pins** removes them all.
5. Rows: `rot` / `sc` / `off` / `grain`, then **set** (for example a sleeve at rot 90: the pattern runs along the
   arm). Set px per cm and sizes, then **Publish**.
6. **Render**: pattern tile / one artwork / one image per piece, a colour and a version, then **Render mockup**
   (download) or **Print files** (size, dpi; PNG plus cut line per piece).

## Pixel editor (`/pixels?t=<id>`, linked from step 2 of `/app`)

The panel map of a template, one palette colour per photo pixel (black = not garment), painted by hand down to a
single pixel: brush (B), not-garment eraser (E), flood fill (G), picker (I / Alt-click), size 1-150 px (`[` `]`),
wheel zoom to 4800 % with a pixel grid, pan (Space / right drag), undo / redo (Ctrl+Z / Ctrl+Shift+Z), colour or
outline view over the white or the original photo, "do not paint over other pieces". **Save** sends the map to
`PUT /templates/{id}/labels`; the pieces (pixel-exact `mask-<piece>.png` masks), meshes, seams and light are rebuilt
from it in ~10 s and published, without an AI call. Where a person added or removed pixels the garment edge is
theirs (hard); elsewhere the automatic soft edge stays.

The automatic build keeps the same map (`labels.png`) and the same pixel masks. Where a hand is in front of the
garment, the few px across the border get the share of cloth in their colour (LAB chroma between the skin's and
the cloth's nearby colours), so the new colour blends into the hand instead of leaving a jagged white ring.

## REST

| Route | Body | Answer |
|---|---|---|
| `POST /templates` | `{imageUrl, id?, name?}` or `{template}` | report: pieces, seams, warnings |
| `GET /templates`, `GET /templates/{id}?version=`, `PATCH /templates/{id}` | patch: name, unit, pxPerUnit, sizes, displacement, shadingStrength, shadingRef, edgeFix | |
| `GET /templates/{id}/image` | | the photo |
| `POST /templates/{id}/segment` | `{rect?: [x,y,w,h], include?: [poly], exclude?: [poly], excludeSkin?}` | + `garment_px` |
| `POST /templates/{id}/pieces` | `{piece, code?, polygon, printable?, z?, snap?, snapRadius?, density?}` | + snapped `polygon` |
| `PATCH` / `DELETE /templates/{id}/pieces/{pid}` | `{polygon?, snap?, printable?, z?, code?, anchorOutline?, density?}` | a new outline rebuilds the mesh and drops its seams |
| `POST /templates/{id}/pieces/{pid}/mesh` | `{density}` | vertices, triangles |
| `PUT /templates/{id}/pieces/{pid}/pins` | `{pins: [{src: [u,v], dst: [x,y]}], anchorOutline?}` | solved pieces, `solve_ms` |
| `PUT /templates/{id}/pieces/{pid}/placement` | `{rotate?, scale?, offset?, grain?}` | |
| `POST /templates/{id}/seams`, `DELETE ...?a=&b=` | `{a, b, between?: [[x,y],[x,y]], tol?}` | pairs; seams with jump |
| `GET /templates/{id}/locate?x=&y=` | | front-most piece + uv (a pin's src) |
| `GET /templates/{id}/labels` (`?legend=1`: the palette) | | PNG, one exact palette colour per pixel, black = not garment |
| `PUT /templates/{id}/labels` | `{image (PNG data URL, the photo's size), publish?}` | pieces, steps; rebuilt from the map, no AI |
| `POST /templates/{id}/shading` | `{strength?, basePercentile?}` | base colour, ranges |
| `PUT` / `DELETE /templates/{id}/pieces/{pid}/blocks/{size}` | `{svg \| dxf (text or data URL), unit?, bleed?, notches?}` | size, notches |
| `POST /templates/{id}/publish` | `{note?}` | version n |
| `GET /templates/{id}/preview?overlay=checker\|checker+grid\|grid\|masks\|garment\|shading&version=` | | PNG |
| `POST /render` | `{templateId, design, color?, version?, displace?, maxSize?, async?}` | PNG (`X-Render-Ms`, `X-Template-Version`) |
| `POST /print-files` | `{templateId, design, size?, dpi?, version?, wait?}` | job: per piece PNG (+ `-cutline.svg`), `shape` |
| `GET /jobs/{id}`, `GET /jobs/{id}/files/{name}`, `POST /batch {calls: [{op, args}]}` | | |

Designs:

- `{mode: "pattern", image, tile, offset}`: a tile repeated over the canvas.
- `{mode: "artwork", image, rect?, fit}`: one image over every piece.
- `{mode: "perPiece", pieces: {F: image, ...}}`: one image per piece.

An image is a `data:` URL, a public `http(s)` URL, or a path inside a read root.

## MCP tools

| Tool | Notes |
|---|---|
| `template_create`, `template_get` | `template_get` lists each mesh by size only |
| `segment_subject` | `rect`, `include` / `exclude` polygons, `exclude_skin` |
| `piece_add`, `piece_update`, `piece_delete` | outline (`snap=true`), `code`, `z`, `printable`, `density` |
| `shading_extract`, `mesh_build` | |
| `template_locate` | photo point → piece + uv |
| `pins_set` | replace a piece's pins and solve |
| `seam_link` | `between` = the seam's ends |
| `piece_placement_set` | rotate / scale / offset / grain |
| `template_publish` | |
| `batch` | edit ops in order; stops at the first failure |
| `preview` | returns the **image** (any overlay) |
| `mockup_render` | returns the **image** + render_ms |
| `print_files_render`, `jobs_wait` | |

The loop for an agent: `preview overlay=checker` → `template_locate` → `pins_set` → `preview` again.

### Pixel harness (`fullprint/pixels.py`): an agent looks at and fixes the panel map px by px

| Tool (REST) | Notes |
|---|---|
| `aop_issues` (`GET /templates/{id}/pixels/issues`) | numbered boxes, worst first, px count per kind: fringe, uncovered, bleed, jagged (any border, panels included), off_edge (a border beside the photo's edge), skin_in. Pixels only, no AI: it misses things, look at each box |
| `aop_view` (`POST .../pixels/view`) | `defects: true` paints the px each check counts; a box zoomed (scale = screen px per photo px; ≥8 draws a pixel grid), lossless PNG; panel borders drawn on the pixel edges in the panel colour (white = garment / not garment), `fill` tints, ruler of photo coordinates; `base` photo / white / original / paint / garment / checker; `marks` frames boxes |
| `aop_pixels` (`POST .../pixels/info`) | per point: panel, photo and white RGB, garment alpha, skin, edge strength, 3×3 neighbours |
| `labels_edit` (`POST .../labels/edit`) | exact ops: rect, polygon (px whose centre is inside), circle, line + width, pixels, fill (4-connected region), grow n (a piece grown / shrunk by n px in a box, smooth), match (magic wand in a box: near an RGB on the photo or white photo, or `white_below` = what the image model did not whiten, i.e. not cloth; `connected_to`); `only` = labels it may overwrite; `box` clip |
| `labels_refine` (`POST .../labels/refine`) | `snap` (borders onto the photo's edges, radii), `grabcut` (a piece vs the rest by colour), `repaint` (the image model repaints the zoomed box, one AI call) |
| `labels_undo`, `labels_apply` | undo keeps 30 steps (`labels_history/`); apply rebuilds pieces, meshes, seams, light and publishes (no AI) |

Lessons from the first run (5 photos, 2026-11-30): the checks are hints - a beige wall next to shaded white cloth,
warm-lit white cloth (skin_in) and blurred edges are flagged wrongly; `aop_pixels` with the white photo's colour
decides (the image model whitens cloth, not walls). Read coordinates off the ruler: photo = box origin + (image px -
ruler) / scale. GrabCut needs a box tight on the strip in question.

The loop: `aop_issues` → `aop_view` a box at scale 8-24 (base photo, then checker) → `aop_pixels` where unsure →
`labels_edit` / `labels_refine` → `aop_view` again → … → `labels_apply` → `mockup_render`.

## Samples (`docs/samples/`, outputs in `out/v2/`)

- `sweatshirt.png` (white; built in the **web editor**, template `white-editor` v4):
  - `white_editor_checker_before_after_pins.jpg`, `white-editor_checker_grid.jpg`, `white_navy_pattern.jpg`, `editor_ui.jpg`.
- `sweatshirt_red_cross.png` (brick red, the wearer's right arm crossing the body; built through **MCP tools only**, template `red-cross` v1):
  - `red-cross_masks.jpg` (occlusion: R z30 over F z10, the hand kept out)
  - `red-cross_checker_before_pins.jpg` / `red-cross_checker.jpg` / `red_checker_before_after_pins_zoom.jpg`
  - `red-cross_shading.jpg`, `red_navy_pattern.jpg` (sleeves rotated so the pattern runs along the arm)
  - `red_black_pattern.jpg` (no fringe), `red_artwork_checker.jpg`
  - `red_print_files_M_block.jpg` (size M from `blocks/front-M.svg` + `blocks/sleeve-M.dxf`, 1 cm bleed).
- `blocks/front-M.svg`, `blocks/sleeve-M.dxf`: sample pattern blocks.
- Phase 1: `sweatshirt.template.json` (hand-written grids; `scripts/aop_sample_template.py`), `out/*.jpg`.

## Open problems

- **Seams.** A link pairs the boundary vertices of both meshes within half a mesh edge (optionally only between
  two ends) and moves each pair to its midpoint. Vertices left unpaired at the ends of a seam can leave a
  sub-pixel gap; it is covered by the 1 px grown masks. A rebuilt mesh drops its links: link them again.
- **Pins.** A pin carries a small patch of the cloth, but bending a strong fold still takes several pins. There is
  no automatic fold fitting from the shading yet (pins are placed by a person or an agent).
- **Segmentation.** GrabCut plus a skin colour rule. A garment in a skin-like tone (beige, salmon) needs
  `exclude_skin=false` and strokes. Trousers next to the garment need a box or an `exclude` polygon.
- **Shading.** Read like the 2D mockups' `_sh` layer: luminance over the lit fabric level (99th percentile by
  default), plus a small sheen on the brightest cloth. Best from the white garment of the auto build. Printed or
  patterned source garments, and strongly coloured light, are not separated.
- **Occlusion.** Per-piece z with outlines. A piece that is both in front of and behind another (a sleeve wrapping
  around) needs to be split into two pieces.
- **Blocks.** SVG paths (arcs as chords), polygons, lines and transforms; DXF LWPOLYLINE / POLYLINE / LINE.
  DXF SPLINE / ARC / INSERT are not read. A block is placed on its piece by centring, so there is no manual
  alignment of a block on the photo piece yet. Notches are drawn in the cut-line SVG, not cut into the PNG.
- **Render time.** About 0.3–0.55 s per 1024×1536 mockup (with shading, edge fix and occlusion). Print files take
  4–15 s per size at 100–150 dpi (a job).
