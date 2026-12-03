---
name: fullprint-grid-piece
description: Fit the print template onto ONE piece of a fullprint mockup (step 3, "ghép template"): machine fit, check, fix the grid with snap / move / affine / smooth until the template's seam sits on the piece's edge. One run per piece; input template_id + piece (F, B, L, R, collar, hem, cuffL, cuffR, hood, pocket).
---

# Fit one piece's print grid

Read `../fullprint-edit/rules.md` first: the person's decisions and known pitfalls for every mockup edit.

Tools (MCP server `fullprint`, http://127.0.0.1:8090): `grid_auto`, `grid_check`, `grid_edit`, `grid_undo`,
`grid_reset`, `grid_reference_view`, `grid_labels`, `print_review`, `scores`. No AI, 0đ, each call 1-3 s. You read the pictures; the code only measures and
moves nodes. Every save publishes the template, so the app and renders use it at once.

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
move from the seam to the edge there, `worst_at` photo px. `issues` lists what fails; `ok` = none.

## Procedure

0. Sleeves (L, R): the machine's own fit is a harmonic map through the piece's mesh - armhole, cuff and both sides
   laid on their seams, folding nowhere, a bent arm too. A saved lattice grid folds at a bent elbow. So first
   `grid_reset` the sleeve and read `scores` step=fit and `print_review` piece: if the sleeve scores >= 90 and the
   squares look right, stop there (do not save a grid); edit a grid only for what the machine fit gets wrong.
1. `grid_auto` template_id piece: the machine's fit (15 x 19 lattice, bands 24 x 4). Read the picture and numbers.
   Then pull the seam onto the edge in passes, far to near: `grid_edit` `[{op: snap, max_px: 130}]`, then 40, then
   20 - after each, keep it only if `seam_to_edge_px.median` dropped and `folds` / `coverage` did not get worse and
   the picture looks right; else `grid_undo`. (On b9b86f833b35 F this took the seam from 11.8 to 2.2 px.)
2. Seams done when `ok` and the picture agrees (green on red all round, except where something covers the piece,
   squares not twisted): go to step 5 (always, when there is a reference picture), then the report.
3. Otherwise fix the worst problem first, one or two ops per call, and look after each call:
   - A side off by <= 30 px: `{op: snap, cols: [..], rows: [..], max_px: 30}` on the block of nodes along that side
     (e.g. the bottom: rows [rows-3, rows]). Snap moves the seam onto the nearest edge and bends the inside
     smoothly.
   - A side off by more (`shift` large, snap found nothing): `{op: move, cols, rows, dx, dy, falloff: 3-6}` with
     dx, dy from that side's `shift`, then snap that block again.
   - The whole template too big / small / turned: `{op: affine, scale, rotate, dx, dy}` (no block = all nodes).
   - Folds or kinks (tangled lines, squares flipped): `{op: smooth, cols, rows, strength: 0.5, falloff: 1}` on the
     tangled block; repeat 2-3 times, or move the block back by hand.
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
   - `grid_labels` piece labels=[{label, x, y}, ...] (local: true, the default). It keeps the grid's place (from the
     seams) and takes only how the squares bend with the folds (needs >= 6 labels); `trend_left_out_px` is the overall drift the
     image model added - expected, ignore it. Then look: squares should bend with the folds, the green seam still on
     the red edge, `folds` 0. Worse (folds, seam off, twisted squares): `grid_undo`.
   - `dropped` labels disagreed with their neighbours (misread or wrong on the picture): fine, unless most were.

## Rules

- Only this piece. Never edit other pieces' grids or the panel map (that is step 2).
- Where a hand / arm covers the piece, the seam may run under it: judge by the visible edge around it.
- Sleeves and cuffs show only half of the flat piece (`sleeve_view`): one side of the green line is the sleeve's
  centre line (the arm's outer line), the other the underarm seam; both should sit on the silhouette. Do not
  change the sleeve's turn yourself (the reference step sets it).
- Last look, always: `print_review` piece - the numbered squares as they really print, defects tinted and
  numbered. A spot with flips (magenta) or tears (red) is a fault to fix; a square repeated, turned or out of order
  is one too, even when the numbers pass.

## Report (a few lines)

`<piece>: ok | not ok` - seam offset median / p90 px, coverage, folds; the ops that helped; what is left (side,
px, why: covered, mask wrong, template mismatch); from the reference: labels used / dropped, what bent.
