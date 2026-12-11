---
name: fullprint-grid-piece
description: Fit the print template onto ONE piece of a fullprint mockup (step 3, "ghép template"): machine fit, check, fix the grid with snap / move / affine / smooth until the template's seam sits on the piece's edge AND the squares keep the garment's 3D form (columns narrowing toward the sides, shoulder rows squeezed). One run per piece; input template_id + piece (F, B, L, R, collar, hem, cuffL, cuffR, hood, pocket).
---

# Fit one piece's print grid

Read `../fullprint-edit/rules.md` first: the person's decisions and known pitfalls for every mockup edit.

Tools (MCP server `fullprint`, http://127.0.0.1:8090): `grid_auto`, `grid_check`, `grid_edit`, `grid_undo`,
`grid_reset`, `grid_reference_view`, `grid_labels`, `print_review`, `scores`. No AI, 0đ, each call 1-3 s. You read the pictures; the code only measures and
moves nodes. Every save publishes the template, so the app and renders use it at once.

## The goal is the form, not only the edge (the person, 2026-12-10)

The seam on the edge is half of it. The person's own grids (gen0040 / 0043 / 0049 / 0035 F) show what a right fit
looks like on a front / back view, and the agents' grids (snap until the seam lies on the edge, squares spread evenly)
were wrong even at score 100:
- **Columns narrow toward both sides**: the torso is a cylinder, the cloth turns away from the camera at the sides.
  Side cells are ~0.3-0.7 of the middle ones' width (gen0040 F: 25 px in the middle, 5-10 px at the sides). Sleeves
  too narrow toward both of their visible edges.
- **Shoulder rows squeezed**: a front view sees the shoulders' top from above; the 3-4 rows on the shoulders are thin
  (8, 8, 13, 19 px against 23 below), the rows under the neck are NOT stretched to meet the collar.
- **Body rows even** from below the shoulders to the hem, rows level and straight (not bowed), columns straight.
- **The seam need not hug the silhouette everywhere**: at the sides the cloth turns out of sight, so the side seam
  may sit on or just behind the visible edge; do not drag interior squares to make the seam touch a bump of the
  outline.
The machine fit now does the columns (`printfile.BODY_CYL`) and the shoulders (`_level_runs`). `grid_check` reports
`col_form` (side / middle cell width, F / B): > 0.85 = printed flat, the piece is not ok. An edit that makes the
squares even again (snap pulling whole columns, `spread` with a negative amount, `affine` on all) is wrong even if
the seam numbers improve: `grid_undo`.

## What the picture shows (`grid_check` / every edit returns it)

- The template's numbered squares laid on the piece by the grid (strong on the piece, faint off it).
- Green line: the template's seam outline (a band - collar / hem / cuff - its box edge; a sleeve or cuff: only the
  half the camera sees, set by `sleeve_view`, default the front view). This must sit on the red line.
- Red line: the piece's edge in the photo. It also runs where something covers the piece (a hand, an arm):
  the seam need not follow those parts.
- Magenta: piece px the grid misses (no design would print there).
- Lattice lines; every 5th is yellow and labelled `c<i>` (column node index) / `r<j>` (row node index) - use these
  indices for `cols` / `rows` in `grid_edit`. `view` gives the mapping: photo px = box origin + picture px / scale.

Numbers: `coverage` (>= 0.99), `folds` (0), `stretch` (<= 4), `seam_to_edge_px` median / p90, and `sides`
(right, bottom-right, bottom, ... around the piece's centre) each with `median_px`, `shift` [dx, dy] = the median
move from the seam to the edge there, `worst_at` photo px. `issues` lists what fails. `ok` is the SAME verdict
`scores` step=fit gives the piece (`verdict`: score, issues - it also weighs the print: flips, squeeze > 2%,
one squeezed / stretched spot >= 1200 px and 0.2% of the piece (`print.warp_spot_px`: squares crushed flat in one
corner - under a hand, below a hood; find it as print_review's blue spot n=1), mirrored, neck_pull, bunched); `lattice_ok` is the lattice-only answer. Bunched nodes come with `bunched_at`
[{c, r, x, y}]: smooth / set exactly those nodes. When no op fixes it, record it with `agent_feedback` kind=grid.

## Procedure

0. Sleeves (L, R): the machine's own fit is a harmonic map through the piece's mesh - armhole, cuff and both sides
   laid on their seams, folding nowhere, a bent arm too. A saved lattice grid folds at a bent elbow. So first
   `grid_reset` the sleeve and read `scores` step=fit and `print_review` piece: if the sleeve's `ok` is true (not
   just its score >= 95: any flip / tear px over 0.05% of the piece, or under 99% covered, fails it) and the squares look right, stop there
   (do not save a grid); edit a grid only for what the machine fit gets wrong. A few flip spots (magenta) of the
   machine fit at a corner or edge (round 20 R: 47 px, score 91, not ok): `grid_auto` the sleeve, then `{op: smooth}`
   / `{op: cover}` on the block round each spot, keep it only if `ok` turns true and nothing else got worse, else
   `grid_reset` and report `not ok` with the spots - never end `ok` on a piece whose `ok` is false.
1. Bodies (F, B): like the sleeves, first `grid_reset` and read `scores` step=fit + `print_review`: the machine fit
   has the form (columns narrowing to the sides, `col_form` < 0.85). When it is `ok`, stop there (no saved grid).
   A saved grid only for what the machine gets wrong, and it must keep `col_form` < 0.85 and the squeezed shoulder
   rows - compare `col_form` before and after every edit.
   The machine fit failing on the shoulder rows (`shoulder_wing`: a gull wing round the collar, or `neck_pull`: the
   rows under the neck bowed up): run `grid_auto` next, before any edit - it tries the shoulder laid partly by row
   (SHOULDER_ALTS 0.15 / 0.3 / 0.5) and keeps the best (gen0058 F, round 58: wing 0.088 unsaved, 0.036 after
   grid_auto, score 77 -> 94; the agent never ran it). Never snap / move the shoulder rows to fix a wing.
   `grid_auto` template_id piece: the machine's fit (15 x 19 lattice, bands 24 x 4). Read the picture and numbers.
   Then pull the seam onto the edge in passes, far to near: `grid_edit` `[{op: snap, max_px: 130}]`, then 40, then
   20 - after each, keep it only if `seam_to_edge_px.median` dropped and `folds` / `coverage` did not get worse and
   the picture looks right; else `grid_undo`. (On b9b86f833b35 F this took the seam from 11.8 to 2.2 px.)
2. Seams done when `ok` and the picture agrees (green on red all round, except where something covers the piece,
   squares not twisted): go to step 5 (always, when there is a reference picture), then the report.
3. Otherwise fix the worst problem first, one or two ops per call, and look after each call:
   - Squares too even across a body (`col_form` > 0.85, a grid saved before the cylinder fit): `grid_reset` first;
     only if a saved grid must stay, `{op: spread, axis: cols, amount: 0.3-0.5}` on the rows below the armpits, then
     check the seam and `col_form` again.
   - A side off by <= 30 px: `{op: snap, cols: [..], rows: [..], max_px: 30}` on the block of nodes along that side
     (e.g. the bottom: rows [rows-3, rows]). Snap moves the seam onto the nearest edge and bends the inside
     smoothly.
   - A side off by more (`shift` large, snap found nothing): `{op: move, cols, rows, dx, dy, falloff: 3-6}` with
     dx, dy from that side's `shift`, then snap that block again.
   - The whole template too big / small / turned: `{op: affine, scale, rotate, dx, dy}` (no block = all nodes).
   - Rows (columns) that should curve the same way across the piece - a dome, a brim, the chest's rows following
     the body - or squares too even where the view foreshortens the sides: `{op: bend, axis: rows|cols, amount}`
     (the middle off the chord by amount x its length, + down / right, 0.03-0.1) and `{op: spread, axis, amount}`
     (the middle cells x (1 + amount), the end ones x (1 - amount)); both symmetric, each run's ends kept, on a block
     (`cols`, `rows`) or all. Check `grid_check` after: the seam must stay on the edge.
   - A rounded surface (a cap's crown, a chest, a shoulder) printed flat - the squares the same size to the rim:
     `{op: dome, amount: 0.2-0.5}` on the block over the bulge (the middle squares grow, those toward the rim shrink;
     < 0 pinches). On a small block the lattice is made finer first (the report's `lattice`): read the new c / r
     numbers in `grid_check` before the next op. Rows bowed where the photo's rows run straight: `{op: straighten, axis, amount: 0..1}`.
   - Folds or kinks (tangled lines, squares flipped): `{op: smooth, cols, rows, strength: 0.5, falloff: 1}` on the
     tangled block; repeat 2-3 times, or move the block back by hand.
   - Piece px left bare (magenta) at a band's tips or a corner, the seam numbers already fine: `{op: cover, cols,
     rows}` on the block round it (nodes nudged only while the bare px drop and nothing folds). dfe2 collar tips:
     304 -> 71 bare px, score 78 -> 99. Do not drag tip nodes by hand: it folded the tip every time.
   - A `warp_spot` (squares crushed flat in one place, blue in print_review): the lattice rows there run together -
     at a corner the frame cuts, `{op: cover}` then `{op: smooth, strength: 0.5}` on the block round it; a spot a
     saved grid made, `grid_reset` and compare. No op removes it: report `not ok` with the spot's box.
   - Worse after an edit: `grid_undo` (30 steps).
4. Stop the seam edits when `ok`, or after ~10 edits without progress, and go to step 5. Do not chase the last 1-2 px:
   the piece's mask itself is only that exact.
5. Then the folds, from the reference picture (when the template has one - `grid_reference_view` answers 404 if
   not; do not make one yourself, the run makes it once per template):
   - `grid_reference_view` piece: REFERENCE (the image model's garment in the numbered squares) | NOW (the current
     grid, red dots on its labels). `labels` lists the piece's labels and where they are NOW.
   - Read on the REFERENCE the centre of every square whose label you can read clearly (photo px from the ruler;
     zoom with a smaller `box` and `scale` 2-3 to read exactly, a few boxes for a big piece). Skip labels hidden,
     cut or doubtful; skip a number that appears twice or does not belong to this piece (a cuff showing BO7 when the
     sleeve's rib ends at BO6). Aim for 15-40 labels spread over the piece.
   - F / B / L / R: `grid_labels` piece mode=bend labels=[{label, x, y}, ...] (bends the machine fit, saves no
     lattice; other pieces: the default local mode). Then look: squares should bend with the folds, the green seam
     still on the red edge, `folds` 0, `bunched` 0, no `neck_pull` / `neck_sag` issue, no `hood_neck` issue (a hoodie's front: the neckline hides inside the hood, never laid on its edge). Worse (folds, seam off, twisted squares, print_review worse):
     `grid_undo`, then `grid_reference_skip` piece reason=<what was wrong, with numbers>.
   - `grid_check` `bend` says whether a reference bend is in force (`labels` > 0) or was dropped (`skip`): read it
     after `grid_reference_skip` instead of guessing from the score (round 26 F).
   - A bend replaces a grid you saved in steps 1-4 (it bends the machine fit, not your lattice): when you saved one
     (snap, cover), compare first - if every readable label sits within ~15 px of its NOW spot, there is nothing to
     bend: `grid_reference_skip` at once with that number (round 24 F bent, lost its snap, fell 96 -> 88, then redid
     the snap). Otherwise bend, and if `ok` turns false only because the saved fix is gone, `grid_undo` and skip.
     A bend that scores lower than the saved grid is not kept: the reply has `kept_previous: true` and
     `tried_score`, your saved grid and the old labels are back - never redo grid_auto / your edits; skip with
     that score as the reason (round 31 F redid its grid after each bend, 19 turns).
   - A hoodie's front with a good reference (the person, 2026-12-08: the reference hides the neckline inside the hood, its rows lie level under the hood's edge, while the machine pins the neck on that edge - `hood_neck` > 1.3): bend with `keep_trend=true` so the reference's overall shift is taken too. Do not skip a reference only because "the bend took only the overall shift" - that shift is the correction; compare `hood_neck` / `neck_pull` before and after, and keep the better.
   - The `hood` piece has no fit yet (the person has not decided how a hood prints): `grid_check` measures it against
     its box (`target: box`), so a hood that is not a box scores 0 whatever you do. Run `grid_auto` once, `grid_check`
     and `print_review` once, then report not ok with the numbers; no snap / bend / labels tries (round 59: 12 turns,
     nothing changed). Vote the existing agent_feedback row (kind grid) instead of a new one.
   - A hoodie seen from the back: the hood hangs over B and hides its neckline. The hood's edge is an OCCLUSION, never
     a seam (the person, 2026-12-11): never snap / move / bend B's top onto the hood's V edge. The machine fit leaves
     that edge free (`printfile.HOOD_BACK_FREE`, the neckline lies hidden under the hood): `grid_reset` B and keep the
     machine fit; if it still fails (round 59: hem corners fanned, `row_even`), report not ok with the numbers.
   - `row_even` > 1.3 (a body's rows much taller in one half than the other: the machine pinned an armpit far off,
     arms hanging close to the body; round 30 B 1.45, ~140 px rows to the armpits, ~80 px below): the piece is NOT ok
     even at score 99 - the reference's evenly spaced rows are the correction. Bend (try `keep_trend=true` too) and
     compare `row_even` before and after; if no bend brings it under 1.3 without breaking the seams, report not ok
     with the numbers and add an `agent_feedback` row (kind grid). Never call it ok on the score alone.
   - **Never end a F / B / L / R run without a decision**: bent (labels kept) or `grid_reference_skip` with the reason
     (Codex drew this piece's squares wrong - which ones -, or the bend made the print worse - by how much). `scores`
     step=reference fails while a piece has neither (the person: "đều thiếu bước Ảnh lưới tham chiếu" - rounds drew
     the picture and silently used nothing).
   - `dropped` labels disagreed with their neighbours (misread or wrong on the picture): fine, unless most were.

## Rules

- Only this piece. Never edit other pieces' grids or the panel map (that is step 2).
- Where a hand / arm covers the piece, the seam may run under it: judge by the visible edge around it.
- Sleeves and cuffs show only half of the flat piece (`sleeve_view`): one side of the green line is the sleeve's
  centre line (the arm's outer line), the other the underarm seam; both should sit on the silhouette. Do not
  change the sleeve's turn yourself (the reference step sets it).
- Last look, always: `print_review` piece - the numbered squares as they really print, defects tinted and
  numbered. A spot with flips (magenta) or tears (red) is a fault to fix; a square repeated, turned or out of order
  is one too, even when the numbers pass. Numbers reading backwards over the whole piece = the print mirrored
  (`print.mirrored`, the piece fails): a code fault of the machine fit, not something to skip the reference for -
  report it.
- A fault no tool here fixes (the machine fit broken by a pose: an arm splitting the body, landmarks wrong): report
  `not ok` with the cause and stop; do not try `grid_labels` free / pinned on a broken fit (round 14: 341 folds).

## Report (a few lines)

`<piece>: ok | not ok` - seam offset median / p90 px, coverage, folds; the ops that helped; what is left (side,
px, why: covered, mask wrong, template mismatch); from the reference: labels used / dropped, what bent.
