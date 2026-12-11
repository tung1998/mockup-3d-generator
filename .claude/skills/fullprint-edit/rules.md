# Rules for editing a fullprint mockup

The person's decisions and the lessons learned while fixing mockups (moved here from the agents' notes, 2026-12-03).
Every skill of this repo that edits a mockup follows them; `docs/ghi-chu-agent.md` has the long history behind them.

## The person's decisions (do not argue them back)

- Harness first (2026-12-07): a problem found (by you or the person) is not fixed until a measure in `scores` flags it
  (with a test) and/or a skill / prompt rule prevents it next time. Fixing one template by hand and moving on is the
  mistake the person called "làm đi làm lại như nhân viên".
- Step 3 lattice: nodes bunched into one point (`bunched` in grid_check) fail the piece even when the print is right.
  The reference step needs a decision per F / B / L / R: `grid_labels mode=bend` or `grid_reference_skip` with why.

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
- **Done means every score passes**: white, split, reference and fit, every piece ≥ 95, not just split. A check
  that flags something wrongly gets its measure fixed (with a test), it is not ignored and the bar is not lowered.
- **Roles**: Codex (0đ) only draws pictures (steps 1, 2, the reference, seam lines); Claude looks, decides and fixes;
  the code measures and gives tools. Never replace the agent's reading of the reference by an automatic fit.
- **Step 3 is done by the machine / agent**, the person does not drag grids; one run per piece.
- **Sleeves**: the visible part is L 0-50 %, R 50-100 % (front view); the reference's red centre line sits on the
  outer edge of the arm. Changing these defaults needs the person.
- Ask before any paid AI call; ask before `grid_reset` or a fresh redo of a step the person did not ask to redo.
- A runner's `usage_limit_reached` / plan limit is an execution failure, not a garment defect: report the step
  unfinished and preserve its work. Do not retry in a loop or switch to a paid provider. The controller stops
  before the piece runs when the reference runner hits this limit.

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
  `wavy`, `uneven`, `ragged`, `nick`, `off_seam`, `bleed`) are in the split score and should be ~0. The split score is also per piece (`pieces`): every piece ≥ 95, so a cuff or collar off its seam fails the step even when the whole map passes.
- `off_seam` judges a border only where a traced stitch line runs PAST it (2026-12-07): a border beyond the end of a line (three-piece corners, a band sewn on top) is no longer flagged. What `off_seam` still flags lies beside a traced line: treat it as a real offset unless proven at scale >= 12.
- `aop_view seams=true` draws the stitches Codex traced (light blue dots) and, bright green, the exact middle line
  `off_seam` measures each piece / piece border against (2026-12-08). Before calling an `off_seam` flag a false one,
  look with seams=true at scale >= 12: green line on the groove and border off it = fix the border; green line off
  the groove and border on it = the trace's fault, report it with `agent_feedback` kind=check (both positions).
- A flagged stretch (`off_seam`, `off_edge`) left as "looks right" must be proven at `aop_view` scale >= 12 on base
  white, with the photo y / x of the stitch groove and of the border. Round 21: a rib hem seam called "on the rib's
  edge" sat 12 px inside the rib (groove y 1281, border y 1293). Codex's traced line itself can be 5-9 px off the
  groove there, and `even_bands` evens the band's width after it: report both as harness faults with numbers.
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
- A tee whose hem is out of frame can get a fake "hem rib" from the AI: merge it into F only when white.png has
  no hem seam. If the seam is visible but the frame cuts the band, preserve the visible band along the WHOLE
  seam, including the middle: border_tour what=seams plus aop_view on base white before reporting (round 36:
  a missing middle segment passed at hem 97). A high score does not prove the band is continuous.
- A rib cut by the photo's frame (a hem running off the bottom) is not judged / evened where the frame is nearer
  than its free edge (`pixels._frame_cut`); before this the harness cut a diagonal strip of B through gen0018's hem.
- Never leave a hand-fixed `labels.png` unbuilt because `labels_apply` would undo the fix: that is a harness fault -
  report it (step not ok, which harness rule, where) so the code gets fixed; the pieces only follow a built map.

## Step 3 (grid) pitfalls

- **The form, not only the edge** (the person, 2026-12-10, from their own grids gen0040 / 0043 / 0049 / 0035 F:
  "quan trọng là hình khối"). Pulling the seam onto the piece's cut line is not the goal by itself. A front / back
  body is a cylinder: columns narrow toward both sides (side cells 0.3-0.7 of the middle ones), the 3-4 shoulder rows
  squeezed thin, the body's rows even, level and straight; the side seam may sit on or just behind the silhouette.
  Sleeves narrow toward both visible edges too. `col_form` (grid_check, F / B) > 0.85 = printed flat, not ok. The
  machine fit has this form (`printfile.BODY_CYL`); saved grids from before 2026-12-10 are flat (ratio 0.98-1.38):
  `grid_reset` them, never snap / spread / affine the squares back to even.

- After a new split, drop the old bend labels (`print_bend.json`) and read the reference labels again.
- The body's armpit landmark is the end of F's run along the sleeve, not a length from the collar.
- A saved grid can be far off (b9b8 F collar 60-80 px): look at `grid_check` before trusting it.
- `grid_from_reference` never on L / R without a saved grid (R dropped 98 → 0).
- Sleeve labels on the reference can repeat (RS50, LS41…): `grid_labels` checks them; skip the doubtful ones.
- A whole piece printing mirrored (numbers backwards) is `print.mirrored` and fails the piece; it is a fault of the
  machine fit, not a reason to skip the reference. Sleeves and bands (cuffs) now keep the print's turn in the
  machine fit: a mirrored saved band grid is redone with `grid_auto` (gen0016 cuffR on an arm raised behind the head). Cuffs are named by the sleeve they touch (arms folded: the R
  cuff lies on the photo's right).
- `sides.run` in grid_check = the worst ~80 px stretch of the seam; > 6 px fails the piece even when every 45°
  sector passes (gen0015: the neckline's bottom 8 px below the collar, F scored 100). Fix it with `grid_edit snap`
  on the nodes round `worst_at`, then look at the neck with `print_review` box.
- `neck_pull` in grid_check (F / B) = the rows just under the neckline's bottom bowed up in the middle more than the
- A hoodie's back under its hood (the person, 2026-12-11: "mũ che đi chứ có phải đường may đâu"): the hood hanging down B is an occlusion; its V edge is never B's neckline. Never snap / move / bend B's top onto it. The machine fit leaves that edge free (`printfile.HOOD_BACK_FREE`); keep it (`grid_reset` a saved B).
- A hoodie's front under its hood (the person, 2026-12-08): the neckline is INSIDE the hood, out of sight; the hood's edge is no seam. Never snap / move the template's neckline onto the hood's edge. `hood_neck` in grid_check (F) = the neck's width (to the armpits') against the template's; > 1.3 = drawn out to the hood's edge, the piece fails. The seam next to the hood is not measured (`sides.top` there is no error). The machine fit still pins the neck on the hood's edge: record it with agent_feedback kind=grid rather than dragging the neck by hand. When the reference draws it right (neck hidden, rows level under the hood's edge), `grid_labels mode=bend keep_trend=true` takes the reference's placement, the hood's edge free.
  chest's rows (F42 tall, pulled up to the collar); share > 0.03 of the body's width fails the piece. The person: a
  front view's shoulders turn away from the camera, so the rows ABOVE the neck's bottom (F27-F33, the tops of F28 /
  F44) are squeezed thin - never pull the rows under the neck up to meet the collar. The machine fit lays that row
  level (`printfile._level_runs`); a saved grid that fails: `grid_reset` (or `grid_auto`), never `snap` / `move` /
  `set` the middle rows up, and keep the bend labels away from the shoulder strip.
  The other way round, `neck_sag` (F only, 2026-12-09): the rows under the neck sag into a U round the collar more
  than the chest's rows, share < -0.04 fails the piece (a striped design shows the stripes hugging the collar). The
  machine fit lays a front's armhole by rows (`printfile._row_shares`); a saved grid that fails: `grid_reset`, never
  `snap` / `move` the middle rows down or the side rows up by hand. Look with `print_review` and a striped design
  (`print-design:<kind>-test-stripes`) before and after.
- Arms folded across the chest split F into an upper and a lower part: `labels_apply` now builds F's shape over the
  arm (`auto.join_parts`: big parts joined across the gap; the mask stays the px) and grid_check does not measure the
  seam hidden under that arm. On a template built before this, `labels_apply` once, then `grid_auto` the pieces again.
  Still open: a forearm across the body pulls the body's landmarks (gen0017), a bent arm's sleeve fit.
- Ribs (collar, hem, cuffs) use band grids (24×4 by default; the collar of dfe2 needs 48×4 + snap).
- A panel map saved from the editor (PUT, pixel-exact) has not been through the harness: `labels_apply` once before
  judging step 2 (dfe2: split 88 -> 94). Any change to the map (`labels_apply`, an editor save) drops the pieces'
  saved step-3 grids: re-run `grid_auto` for those pieces (bands: `grid_auto collar cols=48 rows=4 snap=true`, which
  now also covers the band's tips) and `scores` again.
- Photos are not only front views: back views (body B, each sleeve's back half) and side / turned views (a sleeve's
  outer side to the camera, its design shown) come too. Never write a rule, lesson or prompt line true of the front
  view only without saying so; set `grid_reference view` and `sleeve_view` per photo.
- **Codex only generates pictures, Claude fixes everything else** (the person, said many times): the reference picture is drawn once; a mistake in it is never fixed by redrawing (no `fresh`, no "at most 3 pictures") unless the person asks for a new picture. Drop the wrong labels and fix the grid with Claude's tools; where the picture disagrees with the template geometry (neck cut, half rows), the template wins.
- **Every mistake an image model made goes into the prompt-rules page** (app `#/rules`, MCP `prompt_rules`): one row per mistake, in its part - white (step 1), split (step 2's panel map), reference (step 3's numbered picture), seamlines - with a note of where it happened. Enabled rows are appended to that part's prompt for every template. Mistakes measurable on the template go into code (`gridref.layout_facts`) instead.
- Hand changes survive `labels_apply` (2026-12-07): px changed since the last harnessed build (`labels_built.png`,
  `pixels.hand_zone`, +2 px) are neither snapped to the Codex stitch lines nor harnessed. So put a band seam on its
  real groove with `labels_drag` / `seam_graph_edit`, then `labels_apply`: it stays. `off_seam` may still flag it
  where the Codex line is off the groove; report x, the groove's y and the border's y (a known measure gap).
- **What you were missing goes to `agent_feedback`, not to a question** (the person, 2026-12-08: "what the AI feels
  is missing, which tool would help - that is what we build"). A tool you needed, a check that disagrees with what
  you verified, a harness step that undid your edit, a lattice no op fixes, a Codex mistake the rules already forbid,
  a skill step that misled you: one `agent_feedback` row each (kind, text = what would help, evidence = numbers /
  coordinates) as soon as you meet it. Read the open rows first (`agent_feedback` with no text): a row marked done
  means the tool now exists. End the answer with the rows you added, never with "do you want me to change the code?".
- `labels_undo` also puts back `labels_built.png` as it was (2026-12-08), and every `labels_apply` is one undo step:
  undoing past an apply no longer turns your hand edits into "built" px that the next apply moves.
- `jagged` no longer counts the 1-2 px round a point where three regions meet (2026-12-08): what it still flags at a
  band tip or a three-piece corner is a real step.
