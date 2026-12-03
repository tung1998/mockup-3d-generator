# Rules for editing a fullprint mockup

The person's decisions and the lessons learned while fixing mockups (moved here from the agents' notes, 2026-12-03).
Every skill of this repo that edits a mockup follows them; `docs/ghi-chu-agent.md` has the long history behind them.

## The person's decisions (do not argue them back)

- **After step 1 only the white photo counts.** Paint, judge, fix and score every border on `white.png`
  (`aop_view` base `white` / `photo`), never against `original.png`. The image model draws the white garment
  10-20 px wider at shoulders / sleeves: that cloth belongs to the pieces. Gold labels were drawn on the original,
  so more "errors" against gold is not proof of worse.
- **Fix a border by dragging it** (`labels_drag` from / to / radius) or with the seam graph, not with a polygon
  guessed by eye (the person found those off).
- **Seams to the stitches.** Armpit / collar seams: `labels_refine method=seam` first, then `labels_drag`. Collar:
  `grow: true`, band 12 (band 20 eats the rib). The "đường chỉ" the person means is the dotted top-stitch line.
- **The outline can be edited too**; its first version comes from the white photo.
- **"Làm lại từ đầu" means really redo**: `step_white` / `step_split` with `fresh: true` (no Codex cache) and the
  reference picture (`grid_reference`) again; then refit step 3 - do not patch old saved grids.
- **Done means every score passes**: white, split, reference and fit, every piece ≥ 90, not just split. A check
  that flags something wrongly gets its measure fixed (with a test), it is not ignored and the bar is not lowered.
- **Roles**: Codex (0đ) only draws pictures (steps 1, 2, the reference, seam lines); Claude looks, decides and fixes;
  the code measures and gives tools. Never replace the agent's reading of the reference by an automatic fit.
- **Step 3 is done by the machine / agent**, the person does not drag grids; one run per piece.
- **Sleeves**: the visible part is L 0-50 %, R 50-100 % (front view); the reference's red centre line sits on the
  outer edge of the arm. Changing these defaults needs the person.
- Ask before any paid AI call; ask before `grid_reset` or a fresh redo of a step the person did not ask to redo.

## How to look

- Read the person's circles first (`user_marks`) when they report a problem; close each with `mark_done` + reply.
- Never let an open note go unmentioned: a note not fixed in this turn is listed in the answer with the question
  whether to fix it now (the person saw one ignored after "xin chào").
- Survey a whole border with `border_tour` (16 tiles at 5× per page, `flagged` = only the measured faults) instead of
  guessing where to zoom; then `aop_view` the tiles that need it.
- Scores: `scores` (`checks.score_*`); `print_review` shows the print's faults on the garment (purple = flipped,
  red = torn, blue = squeezed, yellow = stretched) - use it to find, `scores` to judge.
- A thin / squashed piece in step 3 is often a step 2 fault (the piece lost cloth): check `aop_view defects: true`.
- Always look at the picture after a change: the numbers have picked the worse version before.

## Step 2 (panel map) pitfalls

- `labels_apply` runs the harness: drop islands, cloth left out, tinted wall peeled, outline snapped, even ribs,
  wavy seams flattened, borders smoothed, nicks filled, collar tip rims. Its checks (`cloth_out`, `wall_in`, `island`,
  `wavy`, `uneven`, `ragged`, `nick`, `off_seam`, `bleed`) are in the split score and should be ~0.
- Seams between pieces are smoothed automatically after `labels_refine seam`, `labels_drag`, `labels_apply`; a
  manual PUT of labels keeps exact pixels. Do not smooth the whole map again and again (curves shrink ~1 px a time):
  smooth only round the spot.
- `seam_lines` (Codex, ~1-2 min) draws the stitches; run it right after step 2, before `labels_apply`, which then
  follows them. Do not use `paint.png` as seam lines (off by ~8 px).
- A thin occluder in front (necklace, strap) may be cut out of the piece (set to none, `labels_edit`): the photo px
  stay as they are, only the design under it is hidden. The geometry bridges gaps up to ~11 px (`pixels.bridge_labels`:
  meshes, grids, ribs see the whole piece) and the split checks ignore the gap's edges. Wider things (a hand, an arm)
  stay a gap the grid cannot bridge: do not cut those out of a piece.
- A pink strip on a side in the white photo can be a fold reflecting skin colour, not skin: check before trimming.
- A tee whose hem is out of frame gets a fake "hem rib" from the AI: merge it into F.

## Step 3 (grid) pitfalls

- After a new split, drop the old bend labels (`print_bend.json`) and read the reference labels again.
- The body's armpit landmark is the end of F's run along the sleeve, not a length from the collar.
- A saved grid can be far off (b9b8 F collar 60-80 px): look at `grid_check` before trusting it.
- `grid_from_reference` never on L / R without a saved grid (R dropped 98 → 0).
- Sleeve labels on the reference can repeat (RS50, LS41…): `grid_labels` checks them; skip the doubtful ones.
- Ribs (collar, hem, cuffs) use band grids (24×4 by default; the collar of dfe2 needs 48×4 + snap).
