---
name: fullprint-grid-reference
description: Make step 3's reference picture of a fullprint mockup in two steps - first read the actual photo (pose, view, each arm, what is hidden) and write photo notes for the prompt, then have the image model (Codex, 0đ) dress the white garment in the numbered print template, check it against the common mistakes and mark which labels to trust. Codex draws ONE picture; every correction after it is Claude's (labels, grid), never another drawing. Input template_id.
---

# Reference picture: read the photo, then prompt

Read `../fullprint-edit/rules.md` first: the person's decisions and known pitfalls for every mockup edit.

Tools (MCP `fullprint`): `grid_reference_brief`, `grid_reference_lesson`, `sleeve_view`, `grid_reference`, `jobs_wait`, `grid_reference_view`.
Codex only draws, **once per template** (0đ, ~60-120 s). The person's rule: Codex generates the picture, Claude does
all the rest. Never redraw to fix a mistake in the picture: read around it and fix the grid yourself. You decide what to tell it. The general rules are already in the
prompt (`base_prompt`). Your `notes` add what is true of **this** photo, and they override the general rules.

## A. Read the photo (`grid_reference_brief`)

Image 1 is the white garment, image 2 the cut numbered template (body F/B, sleeves RS/LS with a red centre line,
collar C, ribs/cuffs BO). Work out, and write down only what is true:

1. **View**: front / 3/4 (which side turned away) / side / back. On a 3/4 view the centre front line (red on F)
   sits off the middle, towards the far side. On a back view the body is B.
2. **Each arm separately**. Say "the person's right arm (on the image's left)" so left and right are clear.
   - Pose: hanging at the side / bent with the forearm across the body / hand in a pocket / raised / behind the
     body / hidden.
   - **Where the sleeve's red line runs**: the sleeve's centre line is the arm's *outer* line. It goes from the
     shoulder top, down the outside of the elbow, to the outer side of the wrist and the outer edge of the cuff.
     - Arm hanging, front view: the arm's outline away from the body.
     - Forearm across the body: from the shoulder down the outside of the upper arm, then along the forearm's
       outer edge (usually its top or front edge, away from the body), to the cuff.
     - 3/4 view: on the near arm the line is on its outer outline; on the far arm it may be out of sight.
   - The half that shows: only the half of the sleeve piece between the red line and the underarm seam shows.
     The underarm seam runs down the arm's inner side, next to the body. The other half is out of sight.
   - Cuff: seen whole / front half / hidden (hand in pocket, other arm over it).
3. **What covers the garment**: a hand, a forearm, hair, a bag strap. The squares go on *behind* it. Squares on
   either side keep their place, and no square slides out from under the cover.
4. **Cut lines**: where the neckline, shoulders and hem cut F's squares (in image 2). Rows cut in half must stay
   half rows.
5. Anything else odd: a hood, a pocket, a tucked hem, a strong fold.
6. **Set each sleeve's turn** with `sleeve_view` piece L / R. This decides which half of the flat sleeve step 3
   lays on the arm. Think of the sleeve as a tube wrapped round the arm, with its centre line on the arm's outer
   line:
   - `front`: the arm is seen from the front (hanging at the side in a front view). The outer line is on the
     arm's outline away from the body. This is the default.
   - `side`: the arm's outer side faces the camera (a side view, or an arm turned out). The outer line runs down
     the middle of the arm as seen.
   - `3/4`: in between. A number 0..1 also works (0 = front, 1 = side).
   - `back`: a back view.
   Judge each arm on its own (a 3/4 photo: the near arm nearer `side`, the far arm nearer `front`). On a forearm
   across the body, judge by the upper arm. Only call it when the arm is not `front`, or to undo an earlier
   change. It drops that sleeve's grid and its cuff's grid; the piece runs refit them.

7. **Anchors on the photo for the layout facts.** The brief's `layout_facts` (measured on the template by code,
   already in the prompt) say which square the neckline cuts and how deep, what is left of the squares beside the
   neck, and on which row line each armpit sits. Do not restate or change them; give their places on the photo:
   the collar's lowest point (x, y), each armpit (where the sleeve's underarm seam meets the body's side, x, y),
   e.g. "the collar's lowest point is at about x 935, y 200; the armpits at about x 640, y 560 and x 1235, y 565".
   Never give row or column centres: read off the machine grid they are stretched, and Codex then misplaces the
   neck (dfe2 2026-12-03: "F42 centre y 290" made F42 whole under the collar; anchors alone fixed it).
   Take the numbers from the brief's `photo_anchors` (measured on labels.png; its `sentence` is ready to paste),
   never by eye: eyed anchors were 25-35 px off (dfe2's armpits). Where a sleeve hangs over the body's side its
   lowest point against the body is below the hidden armpit: say so. Do not push the layout facts with capitals or
   pixel heights of rows: Codex keeps its squares square anyway, and dfe2 round 4 ("ONLY TWO rows") broke the
   whole picture (bigger squares, 4-row sleeves). A neck-to-armpit depth Codex will not stretch is fixed by
   Claude afterwards (labels near the armpit left out, the machine grid keeps the armpit).

Write `notes` as short plain sentences, one line per point, with photo places ("left of the fist at about
x 600, y 700"). Leave out anything the general rules already say.

## B. Draw (`grid_reference` notes=..., wait_s 0, then `jobs_wait` timeout_s 55 until done)

Call `grid_reference` ONCE with `wait_s` 0: it returns the job id at once. Keep that id, then `jobs_wait` with
`timeout_s` 55 (75 still timed out in round 36), repeating on the SAME job until done. A client timeout is not a
failed drawing: poll that id again. Never call `grid_reference` again while its job runs.

Pass `view` for the photo: `front`, `back` (body B, centre back, each sleeve's back half; also the default when the
photo has B and no F) or `side` (the arm's outer side to the camera: the red line down the middle of the arm as seen,
F and B meeting at the side seam). It is kept with the notes and picks the general rules' wording; the notes still
say which arm turns how. The same ask (same images, prompt) returns the cached picture at once. `fresh: true` only when the person asks for a new picture.
Notes give anchors on the photo (where the collar's lowest point is, which square it cuts), never row/column centres
taken from the machine grid: its rows under the neck are stretched, Codex keeps squares even and then misplaces the
neck (dfe2: "F42 centre y 290" made F42 whole under the collar).

## C. Check the picture (`grid_reference_view`)

Look at it with piece F and a box over the whole garment, then at each sleeve. Go through these common
mistakes (all seen before):

| Mistake | What to add to the notes |
|---|---|
| Red sleeve line down the middle of the arm's front, not the outer line | where exactly the outer line runs on this arm (photo places) |
| Numbers repeated or made up (RS57 twice, F104 twice) | "each number exactly once; on <arm> show RSa..RSb only" |
| Sleeve squares squeezed: the whole sleeve piece crammed into the visible half | "only the half from the red line to the underarm seam shows, squares the same size as on F" |
| Shoulder / hem half rows drawn as whole squares | "row F27..F33 is cut by the shoulder line as in image 2" |
| Squares near a hand or arm shifted, or numbers out of order (F91 next to the fist) | "behind the fist the squares go on: F91 stays above F103" |
| Body squares on the rib or cuff, wrong BO set on a cuff | "the cuff shows BOx..BOy only, no F squares" |
| Template drawing copied onto the garment (green dashed lines, outlines) | "no dashed lines or outlines, only squares, numbers and the red lines" |
| Garment shape, pose, person or background changed | "keep image 1 exactly; only the print changes" |
| Neckline too high: a strip of the shoulder row (F29..F31) shows under the collar at the centre, the square below whole (front view: the shoulders look shorter, Codex keeps the rows and lifts the neck) | "squash the shoulder rows; the collar's lowest point cuts into F42's top as in image 2, no F30 strip under the collar" |
| Squares too big: fewer columns across than image 2 (the half columns at the side / sleeve seams gone), or a whole row skipped (F40 straight to F64) | "7 columns show across the chest: half F39, F40..F44, half F45"; "every row shows: down the red line F42, F54, F66... at about y ..." |
| Sleeve taller in rows than image 2 (tee: 2 whole rows RS20..25, RS29..34 plus thin strips, drawn as 3 rows) | the prompt's layout facts give the rows; if it still happens add a lesson, never more rows - taller squares |
| Collar labels wrong (C missing, F squares on the collar) | "the collar band shows C1..C4" |

Do not redraw. For each mistake found:
- **Write down which labels not to trust** (in the report, for the piece runs): labels in rows / squares the picture
  got wrong (e.g. neck: F29, F30, F31, F42 when F42 is drawn whole under the collar; a sleeve whose numbers are out
  of order). The piece runs drop them and keep the machine grid there; the template geometry (image 2) is the truth
  where the picture disagrees.
- **Teach the next template** (D) when a general rule would have prevented it.
A few repeated numbers alone are fine: the piece runs skip them.

## D. Teach the next run (`prompt_rules` part=reference, or `grid_reference_lesson`)

Every mistake found in C is written down, every run (the person: "nêu các lỗi lại để prompt mỗi lần tạo ảnh chuẩn
hơn"): a general one as a row of the prompt-rules page (`prompt_rules` part=reference, `add` = the rule, `note` =
what went wrong on which template; the person reads and edits them at app `#/rules`), a measurable one on the template as a layout fact in code
(`gridref.layout_facts` / `sleeve_facts`), one true of this photo only in its notes. Report each with where it went.

The prompt carries a list of lessons, shared by every template (see `lessons` in the brief). It should get better
with every run:
- The last picture made a mistake that a general rule would prevent, and no lesson covers it yet: add one. Make it
  a short instruction to the image model, with no photo-specific places.
- A lesson made things worse or turned out wrong: remove it (by its index).
- Mistakes that belong to this photo only go in this photo's notes, not in the lessons.

## Report (a few lines)

- The notes you sent (short).
- Labels not to trust (piece, labels, why).
- What is still wrong on the last one (piece, mistake), or "ok".
- Lessons added or removed.
