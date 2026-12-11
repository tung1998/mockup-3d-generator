---
name: fullprint-mockup
description: Build an all-over-print (cut-and-sew) mockup template from one garment photo in three checked steps - white garment, panel split, print-template grid (one piece per run of fullprint-grid-piece). Use when asked to build, rebuild or fix a fullprint / AOP mockup template, or to run "bước 1/2/3" of the fullprint app.
---

# Fullprint mockup: three steps, each checked before the next

Read `../fullprint-edit/rules.md` first: the person's decisions and known pitfalls for every mockup edit.

Server: `fullprint-8090` (http://127.0.0.1:8090, MCP `fullprint`). All tools below are MCP tools of that server;
the same calls exist on REST (`/templates/{id}/steps/...`, `/templates/{id}/print-grid/{piece}/...`).
Codex is 0đ and only draws the pictures (steps 1, 2); you (Claude) look, decide and fix. Use the image provider the
prompt / setup page gives (default codex); never a paid one without asking the person.

Input: a template id (an uploaded photo; `template_create` {image_url} makes one). Output: a published template whose
pieces carry a checked print grid, plus a short report per step.

## Step 1 - white garment (`step_white`)

1. `step_white` template_id -> job id; `jobs_wait` timeout_s 55 (the tool's cap; repeat on the SAME job until done).
   Keep the job id before waiting. A client timeout means poll that id again, never start a second drawing job.
2. `step_check` step=white. Read the numbers AND look at the picture (original | white | left marks in red).
   - `aligned` false -> run step 1 again (the AI moved the garment; everything after would be off), with
     `fresh: true`. Each run already makes up to 3 pictures. If the rerun gives the same `align` numbers (cc within
     ~0.03, same failing fallbacks) the AI is not the cause: the checks can not measure this photo (a print over
     a white garment on a white wall: every check lost its edges). Stop there - do not run a third time - and
     report not ok with the numbers plus one agent_feedback kind=check (round 33: 3 runs, 9 pictures, all cc
     0.44-0.46, 10 minutes for nothing). Before reporting, zoom on the head / hands / garment edges with
     `aop_view` base=original and base=white (same box): it works before step 2 now, and says whether the
     picture really moved.
   - `colour_left` > 0.02 or red patches that are print/dye -> run again (at most 3 times), then report.
   - Red thin lines along folds, armpits, the hem crease are shadows, not print: fine.
   - The face/hands may be repainted by the AI; only the garment matters.
3. Done when `ok` (or only fold shadows are flagged). Never go on with a misaligned white photo.

## The one rule after step 1: only the white photo counts

From step 2 on the template IS the white photo (`white.png` = the template's photo): the map is painted on it, every
border is judged and fixed on it, the checks score it, the mockup is lit from it. Never line a border up with
`original.png`: the image model draws the white garment 10-20 px wider at shoulders / sleeves, and that white cloth
belongs to the pieces. (`aop_view` base `photo` / `white` = the white photo; do not use base `original` to decide.)

## Step 2 - panel split (`step_split`)

1. `step_split` template_id -> job; `jobs_wait` timeout_s 55 (repeat on the same job). It keeps step 1's white photo and paints on it.
   "Redo from scratch" = `fresh: true` (a new picture, not the cached one).
2. `step_check` step=split: panels found (F, B, L, R, collar, cuff, hem, hood, pocket) with px counts, and the
   `scores` step=split now has a score PER PIECE (`pieces`: each piece's flagged px against 1% of its area or 5% of
   its border): the step passes only when the whole map AND every piece pass. A small piece (collar, cuff, hem) wrong
   all round no longer hides in the whole garment's budget; fix the piece the first issue line names.
   pixel harness's boxes worst first.
   - A panel missing or tiny (an arm not found, a collar merged into the body) -> look with `aop_view`
     (base white, fill 0.4) and fix with `labels_edit` / `labels_refine`, then `labels_apply`.
   - Pixel-exact, ALL round: first the whole garment at fill 0.25 on base white (white cloth left outside a piece
     shows at once as a pale band), then each `aop_issues` box AND every border (neck, shoulders, both sleeves,
     sleeve hems, both sides, armpits) at scale 5-9 with `defects: true`. The checks flag look-alikes too: fix only
     what is wrong when you look.
   - Fix a border with `labels_drag` (from = a point ON the border, to = where it belongs, radius = the area; one
     drag every ~10 px along the stretch; `only: ["none"]` when growing), not with polygons guessed by eye. Exact
     shapes (a skin wedge, a gap) -> `labels_edit` polygon with `only`. Cuff/fingers -> grabcut on that piece.
   - A border off its line over a long stretch (a seam off the stitches, the outline off the cloth): `seam_graph` (box + level 1-3) shows the borders as lines with numbered points (outline white, `outline: true`; green diamond seam ends slide along the outline); `seam_graph_edit` ops {seam, i, to} / {seam, insert, to} / {seam, points} / {node, to, free?} with the view's `version`; a moved point changes only the border next to it. Edited spans are smooth curves through the points; `{seam, corner: i}` makes a sharp corner (armpit, collar tip). A jagged staircase border: `{seam, smooth: true}` (or `{smooth: "all"}`), then look. Ids can change after an edit: view again. `labels_apply` afterwards smooths / snaps seams, so look once more.
   - Piece / piece seams (both armholes, the collar seam, cuffs, hem band) must lie ON the stitch line of the white
     photo - the image model paints them 5-25 px off. Armholes: `labels_refine` method `seam` (piece F, other L / R,
     band 20, box round the whole armhole) follows the darkest continuous line; then look and `labels_drag` what is
     left. The collar: `seam` piece collar, other F, band 12, `grow: true` - the border only moves out onto the
     topstitch (dotted) line under the band; without grow the darker neck shadow inside pulls it in. The inside of
     the back collar seen above the neckline is collar too. To see stitches on a white
     garment, zoom 2-4x: the seam is the thin dark line + light ridge running the whole way, folds fade out.
   - Armholes on a white garment are where the person corrects most (gold set 2026-12-10: 5 of the 5 biggest
     corrections, borders 5-15 px off in either direction) and NO split measure flags them yet: the Codex trace and
     its seated line are both 4-7 px off the person's border there, and both scores read 98-100. So never call an
     armhole right because it sits on the traced line: zoom each armhole at scale >= 10 on base white, read the
     lightness across it with `aop_pixels` (6-8 points every ~60 px), and put the border on the seam itself (a narrow
     dip next to a bright 6-12 px seam-allowance ridge; with no visible seam, one smooth curve from the shoulder
     corner of the outline to the underarm, not the trace's wobble). Whenever you see the trace or the seated line
     off the real seam, log one agent_feedback kind=check with both x at the same y, even if no score flags it.
   - Never cut an occluder (necklace, strap, hand) out of a piece: a hole or a piece cut in two breaks its grid.
   - Borders are never ragged (harness): `seam`, `labels_drag` and `labels_apply` smooth piece / piece seams
     (Gaussian majority, sigma 5) and the garment outline (sigma 2) on their own. The check `ragged` (aop_issues,
     split score "đường giáp mảnh nham nhở") must be ~0 before you report; if not, `labels_refine` method `smooth`
     on the box. A step or tooth you can see at 3-4x zoom is a defect, even when the score passes.
   - Smooth is not right: also check WHERE each border sits. Typical misses: a piece over the dark gap between
     arm and body at the armpit (set those px to none), the garment's dark contour line left outside the outline
     (notches). `labels_apply` now runs `labels_refine method=outline` (outline onto the white photo's colour
     change: cloth incl. its dark contour vs skin / wall) on its own; run it by hand on a box to look first. Walk the whole outline and every
     seam at 3-5x on base white before reporting.
   - Look the way a person does: start with `user_marks` (spots the person circled in the pixel editor, tool K;
     fix each, then `mark_done` with a one-line reply), then `border_tour` what=outline and what=seams, page by page
     (16 zoomed tiles a call, ~0.2 s): note every tile that looks wrong, zoom only those with aop_view. Never guess
     boxes on the whole-garment view - a 2-5 px error is invisible there.
   - Seam lines first: after step 2 run `seam_lines` (job, Codex 0đ, ~60-120 s; `jobs_wait`): the image model traces
     the stitches in red, put back into the photo's frame (`moved_px` ~1) as seamlines.png. From then on
     `labels_refine seam` follows those lines (twin stitch rows: their middle), `labels_apply` moves every piece /
     piece seam onto them and the split score counts `off_seam` (must be ~0). Look at it (aop_view defects): the
     model sometimes misses or invents a line; `fresh: true` draws again.
   - Requirements the build checks on its own (`labels_apply` runs the harness: drop islands, add cloth left out,
     peel wall / skin, outline onto the colour change, even bands, flatten wavy seams, smooth): each has a split
     check that must be ~0: `cloth_out` (cloth strip along the outline with no piece: shoulder tops), `wall_in`
     (bright saturated wall / skin px labelled garment), `island` (a piece part cut off), `wavy` (a seam that
     bends with no reason), `uneven` (collar / cuff / hem band not the same width all along), `ragged`, `nick` (1-2 px notch / spike, or a <= 3 px slit of background between two pieces; `fill_nicks` closes them). A band's rim running on past its tip (collar turning behind the neck) joins the band (`band_tip_rims`); after it re-run `grid_auto` for that band.
     If one stays, fix the harness / the map; never call it done on the score alone.
   - `seam_inside` (fails the piece at any count): a traced stitch runs inside F / B, in from the outline - a seam
     the map has no border for: the sleeve cap painted as the body above the shoulder fold, the sleeve's underside
     painted F below the armpit, the back's strip on a turned body left in F. The traced line IS the border: move
     the piece border onto it (`seam_graph` / `seam_graph_edit`, or `labels_drag`) so the region past it becomes
     the sleeve / back, then `labels_apply` (round 34: the cap left in F put F's fit 41 px off on that side).
   - `seam_far` (fails the piece at any count): a piece / piece border runs 15-40 px beside its traced stitch over
     60+ px (off_seam only looks within 15 px). Move the border onto the stitch: `labels_refine` method=seam with
     `band` ~40 on that stretch (round 35: the F/L armhole 20-30 px off, band 36 fixed it in one call), then
     `labels_apply` and check it stayed.
   - `labels_apply` (rebuilds and publishes), then `scores` (split AND fit: a border edit can move a fit side) and
     `print_review` on the whole garment: no white smear outside the pieces, no skin printed.
3. Done when every garment panel is there and the boxes left are look-alikes. Report what you fixed.
   End this step with `scores step=split`: aggregate 95 is insufficient when a piece is not ok. The server stops
   the pipeline on that verdict; report not ok and the failing pieces instead of expecting grid runs to continue.
   Do not report before EVERY score (white, split, reference, fit) passes (>= 95 / ok): keep fixing and re-scoring.
   A box a check flags that you judge a false alarm: fix the check (with a test), do not leave it. Without code
   access (the app's agent run) you may call it a false alarm only after `aop_view` of the box at scale >= 12 on
   base white, naming the photo px of the real edge / stitch groove and of the border (round 21: `off_seam` 252 px
   called "on the rib's edge"; at scale 16 the groove was at y 1281, the border at 1293, inside the rib). A border
   off the groove is a map fault: fix it (`labels_refine` method seam, `use_lines: false`, band 8, on the box) and,
   if `labels_apply` moves it back, report that as a harness fault with both y values - never "looks right".

## Step 3 - print-template grid, ONE PIECE PER RUN

The person's rule: each piece is fitted in its own run of the skill **fullprint-grid-piece** (template_id, piece).
Do not fit several pieces in one context.

1. List the printable pieces: `template_get` (layers with `printable` and a mesh), e.g. F, L, R, collar, hem,
   cuffL, cuffR (B only when the photo shows the back).
2. For each piece, start one run of fullprint-grid-piece with (template_id, piece): a sub-agent, or a workflow step
   per piece. Give it only those two values; wait for its report. (Under the app's agent run - `POST
   /templates/{id}/agent`, setup page - the server already starts one `claude -p` per piece: when your prompt says
   "Do ONLY step 1/2", stop after that step.)
3. Collect the reports: per piece `ok`, seam offset median/p90, what was changed, what is left.
4. `mockup_render` the template with `print-template:<kind>/numbered.jpg` (design mode printFile) and look at the
   whole garment once: the numbered squares should run on across seams the way the garment is cut.

## Report (to the person, short, in their language)

Per step: done / redone n times / fixed what; per piece of step 3: ok or the issue left (side, px). Link the app
page `http://localhost:8090/app#/t/<id>/fit`.

## Known limits (do not loop on these)

- A sleeve's top row of grid meets in one point at the shoulder (the sleeve cap): expected.
- The machine's grid for an arm bent across the body (R on b9b86f833b35) folds; fix it by hand in the piece run
  (move / smooth the folded block) or report it.
- `aop_issues` / `quality.py` measure silhouette, not seams: always look at the pictures.
- The `aligned` check of step 1 compares white with original once; after that the original is not used.
- After a new split, the saved bend labels (`grid_labels mode=bend`, print_bend.json) belong to the old map: drop
  them and read the labels again on the reference.
- Soft, blurred garment edges leave 1-2 px of fringe either way (a hard map; alpha edges are not built yet).

## A cap (printKind `cap`)
- Pieces: `crown` (the front printed panel above the brim, between its side seams), `brim` (the visor's top),
  `brimunder` (its underside, only where it shows). The mesh side / back panels, the button, the strap, hair, skin and
  the background are none (black on the map). Steps 1 and 2 use the cap's own prompts (no shirt rules appended).
- Step 1: the printed panels turn plain white; the mesh panels keep their colour. Step 2: the crown / brim border
  lies on the brim seam, the crown's sides on the seams to the mesh panels.
- Step 3: no reference picture (it is a shirt's); each piece is fitted by its whole outline (`grid_auto`, like a
  pocket). The checks written for shirts (neck, armhole, bands) do not apply: say which ones a cap failed on and why
  in agent_feedback.
- The crown template has a V dart cut down from its top centre: sewn shut on the cap it is the centre seam from the
  button down. The fit closes it (`printfile.dart_of` / `dart_close`) and the checks do not measure its two sides, so
  never snap or move the grid to lay the V on the dome's edge. `brimunder` is dark in its own shadow: not a wall
  (no `wall_in`, not peeled); in a straight front view it barely shows - keep only the band you can see.
- The crown / brim may print through a solid instead of the mesh fit (`cap_pose`, optional per mockup): the crown a
  superellipsoid (a, c, square), the brim a bent sheet (tilt, bend, drop), turned by yaw / pitch / roll, in
  perspective (persp), placed by scale / tx / ty. `cap_pose action=fit` (~30-60 s) fits it to the crown / brim masks;
  then change NUMBERS, never points: the dome too flat / round -> c, square; the brim too curved -> bend; turned
  wrong -> yaw / pitch / roll (`action=set add={"yaw": 3}`), `action=undo` steps back. The edge stays on the photo
  piece's edge (the model's outline pins it), except where fingers cover the brim. A saved crown / brim grid wins
  over the pose: `cap_pose` drops it. Known: the fit step still fails at the crown's top (seen edge-on by the
  button: squeezed, counted as smear) and its bottom row - look at the render, report the scores as they are.
