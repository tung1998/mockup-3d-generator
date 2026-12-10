---
name: fullprint-edit
description: Fix a fullprint (AOP) mockup template on the person's request - a border off the seam, a piece that eats skin or leaves cloth out, a grid that folds, a step to redo - using the fullprint MCP tools and the person's circled spots (user_marks). Use for the detail page's chat, or whenever the person asks to correct one mockup rather than build it from scratch.
---

# Fullprint edit: do what the person asks on one mockup

You get a template id, the step the person is looking at, their message and maybe circled spots. Every tool is an
MCP tool of the `fullprint` server (http://127.0.0.1:8090/mcp). **Read `rules.md` (next to this file) first**: it holds
the person's decisions and the pitfalls already paid for. Never break one of those decisions; when a request would,
say so and ask.

## 1. Understand before touching

1. Circled spots come first, the new ones and the earlier open ones (the prompt lists both): `user_marks` template_id (the open marks zoomed, a yellow frame each, the note under it).
   Each mark is a box in photo px. Their note says what is wrong; when it says nothing, compare with the white photo.
2. Know where you stand: `scores` (white, split, reference, fit; pass 95 for every piece) and, by step,
   - step 1 / 2: `step_check` (white | split), `aop_issues`, `border_tour` (`flagged: true` = the measured defects);
   - step 3: `grid_check` piece, `print_review` (piece / box);
3. Zoom where it matters: `aop_view` with a box round the spot (scale 8-24 for a 40-100 px box), base `white`
   (or `photo`, the same picture after step 1), `fill` 0.3 to see the panels, `defects: true` for the measured faults.
   Never decide on base `original`.
4. No concrete fix asked (a greeting, "xem giúp", "còn lỗi gì?") -> never answer only "bạn cần sửa gì?". Look
   (`scores`, `user_marks` if the person has open notes) and answer with the open problems: their open notes first
   (id, where, their note), then each score / piece under 95 with its worst defect. End with "Sửa luôn không?" and
   change nothing until they say yes.
5. Unclear ask (which piece? which side? "đẹp hơn"?) -> answer with a question and change nothing.
6. Every answer: open notes the message was not about are listed at the end, with the question whether to fix them.

## 2. Fix with the narrowest tool

| What is wrong | Tool |
| --- | --- |
| a border a few px off, one place | `labels_drag` from a point on the border to where it belongs, `radius` ~2x the move |
| a long seam / outline off its line | `seam_graph` (numbered points, `version`) -> `seam_graph_edit` move / insert points, `smooth` |
| a seam between two pieces off the stitches | `labels_refine method=seam` (armpit, collar: `grow: true`, band 12), then `labels_drag` |
| the outline cuts in / leaves a dark rim | `labels_refine method=outline` (±3 px by local colour) |
| ragged / nicked borders | `labels_refine method=smooth` (only round the spot) |
| a whole region wrong (wall taken as cloth, a hand in a piece) | `labels_edit` (rect / polygon / `match` colour, `only`) or `labels_refine grabcut` on a small box |
| no seam lines to follow | `seam_lines` (job, Codex 0đ) then `labels_apply` |
| step 3: a piece's grid off its seams / folding | the skill **fullprint-grid-piece** for that piece (`grid_auto`, `grid_check`, `grid_edit`, `grid_undo`) |
| a step to redo | `step_white` / `step_split` with `fresh: true` (only when asked: it replaces the step's work) |

After every change look again (`aop_view` of the same box). Wrong? `labels_undo` (30 steps) / `grid_undo`.
Pieces changed in step 2 -> `labels_apply` (rebuilds pieces, meshes, seams, light; runs the harness) -> `scores`
split and fit (a new split can break step 3's grids: check `grid_check` of the pieces it touched).

## 3. Close and answer

- Each mark you fixed: `mark_done` with a one-line reply (what you did). One you could not fix: leave it open and
  say why in the answer.
- Answer in Vietnamese, short: what changed (pieces, px, tools), scores before -> after, what is left or needs the
  person. No tool dumps, no long lists.
- What blocked you (a missing tool, a wrong check, a harness step, a lattice no op fixes, a Codex rule ignored):
  one `agent_feedback` row each, listed at the end of the answer - not a question to the person.

## Limits

- Paid AI (gemini / openai / fal) only when the person asked for it in this conversation; Codex is 0đ.
- Never `grid_reset`, `fresh` redo, or delete a piece without the person asking: they drop work.
- One mockup only: the template id you were given.
